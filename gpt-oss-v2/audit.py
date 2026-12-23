"""Hibiscus phase 2 offline data validation. No downloads, GPU, model calls or code execution."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

CATEGORIES = ("zh_multiturn","code","math","tool_use","uncertainty","instruction","safety")
P2_TRAIN = 42
P2_HOLDOUT = 14

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def normalize(s):
    return re.sub(r"[^\w]", "", s.casefold())

def prompt_text(messages):
    return "\n".join(m["content"] for m in messages if m["role"] == "user")

def grams(s):
    s = normalize(s)
    return {s[i:i+5] for i in range(max(1,len(s)-4))} if s else set()

def similarity(a,b):
    a,b=grams(a),grams(b)
    return len(a & b)/len(a | b) if a | b else 1.0

def validate_messages(messages, ends_with):
    assert isinstance(messages,list) and messages
    assert len(messages)%2 == (1 if ends_with=="user" else 0)
    for i,m in enumerate(messages):
        assert set(m)=={"role","content"}
        assert m["role"] == ("user" if i%2==0 else "assistant")
        assert isinstance(m["content"],str) and m["content"].strip()
        # Raw Harmony special tokens are intentionally absent: use model chat template.
        assert not ("<|start|>" in m["content"] or "<|message|>" in m["content"])
    assert messages[-1]["role"] == ends_with

def export_sft(rows):
    # TRL conversational prompt-completion avoids training on prompt tokens.
    # For multi-turn records, only final assistant answer is the completion.
    return [{"prompt":r["messages"][:-1],"completion":[r["messages"][-1]]} for r in rows]

def audit(train,holdout,prior_train=(),prior_holdout=()):
    assert len(train)==P2_TRAIN and len(holdout)==P2_HOLDOUT
    assert Counter(r["category"] for r in train)=={c:6 for c in CATEGORIES}
    assert Counter(r["category"] for r in holdout)=={c:2 for c in CATEGORIES}
    assert len({r["id"] for r in train+holdout})==len(train)+len(holdout)
    assert len({r["family"] for r in train+holdout})==len(train)+len(holdout)
    for r in train:
        assert set(r)=={"id","category","family","messages"}
        validate_messages(r["messages"],"assistant")
    for r in holdout:
        assert {"id","category","family","messages","rubric"} <= set(r) <= {"id","category","family","messages","rubric","expected","tests"}
        validate_messages(r["messages"],"user")
        assert isinstance(r["rubric"],list) and len(r["rubric"])==3
        assert all(isinstance(x,str) and x.strip() for x in r["rubric"])
    a=[prompt_text(r["messages"]) for r in train]
    b=[prompt_text(r["messages"]) for r in holdout]
    old_train=[prompt_text(r["messages"]) for r in prior_train]
    old_hold=[r["prompt"] for r in prior_holdout]
    assert len(set(map(normalize,a+b)))==len(a)+len(b)
    max_sim=max((similarity(x,y) for x in a+old_train for y in b+old_hold),default=0.0)
    assert max_sim < 0.75, "Likely near-duplicate between training and holdout"
    assert not set(map(normalize,a+old_train)) & set(map(normalize,b+old_hold)), "Prompt overlap"
    assert not set(map(normalize,a)) & set(map(normalize,old_train)), "Repeated phase-1 train prompt"
    exported=export_sft(train)
    assert len(exported)==P2_TRAIN and all(r["completion"][0]["role"]=="assistant" and r["prompt"][-1]["role"]=="user" for r in exported)
    return {"training":len(train),"holdout":len(holdout),"strata":dict(Counter(r["category"] for r in train)),
            "holdout_strata":dict(Counter(r["category"] for r in holdout)),
            "max_character_5gram_jaccard":round(max_sim,6),"exact_overlap":0,
            "caveat":"Lexical checks do not prove semantic independence. Human review required; holdout is not a public benchmark."}

def self_test():
    assert similarity("abc123","abc123")==1
    assert similarity("abc123","xyz789")==0
    try:
        validate_messages([{"role":"assistant","content":"x"}],"user")
    except AssertionError: pass
    else: raise AssertionError("Invalid roles accepted")
    try:
        validate_messages([{"role":"user","content":"<|start|>"},{"role":"assistant","content":"x"}],"assistant")
    except AssertionError: pass
    else: raise AssertionError("Raw control token accepted")
    assert export_sft([{"messages":[{"role":"user","content":"1"},{"role":"assistant","content":"2"},{"role":"user","content":"3"},{"role":"assistant","content":"4"}]}])[0]["completion"]==[{"role":"assistant","content":"4"}]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-output",type=Path,help="Optional new local JSONL file. Not uploaded.")
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    paths=[here/"train-v2.jsonl",here/"holdout-v2.jsonl",here.parent/"gpt-oss-v1"/"train-v1.jsonl",here.parent/"gpt-oss-v1"/"holdout-v1.jsonl"]
    train,holdout,old_train,old_holdout=map(read_jsonl,paths)
    self_test()
    result=audit(train,holdout,old_train,old_holdout)
    result["sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if args.sft_output:
        with args.sft_output.open("x",encoding="utf-8") as f:
            for r in export_sft(train):
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
