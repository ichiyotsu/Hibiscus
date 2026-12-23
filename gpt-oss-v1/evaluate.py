"""Audit v1 synthetic data or evaluate an already-loaded LOCAL Ollama model."""
import argparse, json, re, time, hashlib
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

HERE = Path(__file__).resolve().parent

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def audit(train, holdout):
    assert len(train) == 60 and len(holdout) == 16
    assert len({r["id"] for r in train+holdout}) == 76
    assert all([m["role"] for m in r["messages"]] == ["user","assistant"] for r in train)
    prompts = {r["messages"][0]["content"].strip() for r in train}
    assert len(prompts) == len(train)
    assert len({r["prompt"] for r in holdout}) == len(holdout)
    assert not prompts.intersection(r["prompt"].strip() for r in holdout)
    assert all(("exact" in r) != ("contains" in r) for r in holdout)
    return {"training_records":len(train),"holdout_records":len(holdout),"duplicate_prompts":0}

def score(row, answer):
    answer = answer.strip()
    if "exact" in row:
        return answer == row["exact"]
    return all(token in answer for token in row["contains"])

def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request("http://127.0.0.1:11434"+path,data=data,headers={"Content-Type":"application/json"})
    with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=180) as resp:
        return json.loads(resp.read(2_000_000))

def evaluate(rows, model):
    # Refuse to pull or initialize an unloaded model; this is not training.
    running = request("/api/ps")
    if not any(m.get("name")==model or m.get("model")==model for m in running["models"]):
        raise SystemExit("Requested local model not already running. No model load attempted.")
    results = []
    for row in rows:
        t = time.monotonic()
        response = request("/api/chat",{"model":model,"think":"low","stream":False,
            "messages":[{"role":"user","content":row["prompt"]}],
            "options":{"num_ctx":1024,"num_predict":512,"temperature":0,"seed":42}})
        answer = response["message"]["content"]
        results.append({"id":row["id"],"pass":score(row,answer),"answer":answer,"seconds":round(time.monotonic()-t,2)})
    return {"model":model,"n":len(rows),"passed":sum(r["pass"] for r in results),"results":results,
            "warning":"Exact/keyword smoke checks, not a benchmark or semantic truth assessment."}

def self_test(train,holdout):
    audit(train,holdout)
    assert score({"exact":"70"},"70")
    assert not score({"exact":"70"},"700")
    assert score({"contains":["不能","训练"]},"不能，尚未训练。")
    assert not score({"contains":["不能","训练"]},"不能。")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",help="Specify already-running local model only; no downloads.")
    p.add_argument("--out",type=Path,help="Write output to a new local JSON file.")
    args=p.parse_args()
    paths=[HERE/"train-v1.jsonl",HERE/"holdout-v1.jsonl"]
    train,holdout=map(read_jsonl,paths)
    self_test(train,holdout)
    result={"audit":audit(train,holdout),"dataset_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}}
    if args.model:
        result["evaluation"]=evaluate(holdout,args.model)
    else:
        result["evaluation"]="not run: no model requested"
    rendered=json.dumps(result,ensure_ascii=False,indent=2)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            f.write(rendered+"\n")
    print(rendered)

if __name__ == "__main__":
    main()
