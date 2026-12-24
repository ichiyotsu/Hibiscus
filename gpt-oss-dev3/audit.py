"""Offline Dev.3 candidate audit; never downloads, trains or invokes a model."""
import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("v2_audit", ROOT / "gpt-oss-v2/audit.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)

def read(name):
    return v2.read_jsonl(ROOT / name)

def audit():
    train = read("gpt-oss-dev3/train-dev3.jsonl")
    holdout = read("gpt-oss-dev3/holdout-dev3.jsonl")
    past_train = read("gpt-oss-v1/train-v1.jsonl") + read("gpt-oss-v2/train-v2.jsonl")
    prior_holdout = read("gpt-oss-v2/holdout-v2.jsonl")
    old_holdout = read("gpt-oss-v1/holdout-v1.jsonl")
    assert Counter(x["category"] for x in train) == {k:6 for k in ("emotion","continuity","natural","preference")}
    assert Counter(x["category"] for x in holdout) == {
        "emotion":3,"continuity":3,"natural":3,"preference":3,"code":2,"math":2}
    assert len({r["id"] for r in train+holdout}) == len(train+holdout)
    assert len({r["family"] for r in train+holdout+prior_holdout}) == len(train+holdout+prior_holdout)
    for r in train: v2.validate_messages(r["messages"],"assistant")
    for r in holdout:
        v2.validate_messages(r["messages"],"user")
        assert len(r["rubric"]) == 3 and all(isinstance(x,str) and x.strip() for x in r["rubric"])
    # Preserve general ability: three previously TRAIN-only examples per stratum, never holdout data.
    replay = []
    for category in ("code","math","tool_use","uncertainty","instruction","safety"):
        matching = [r for r in past_train if r.get("category") == category]
        assert len(matching) >= 3
        replay.extend(matching[:3])
    combined = train + replay
    train_prompts = [v2.prompt_text(r["messages"]) for r in combined]
    hold_prompts = [v2.prompt_text(r["messages"]) for r in holdout+prior_holdout]+[r["prompt"] for r in old_holdout]
    assert not set(map(v2.normalize,train_prompts)) & set(map(v2.normalize,hold_prompts))
    assert len(set(map(v2.normalize,train_prompts))) == len(train_prompts)
    new_prompt = [v2.prompt_text(r["messages"]) for r in train]
    past_prompts = [v2.prompt_text(r["messages"]) for r in past_train]
    assert not set(map(v2.normalize,new_prompt)) & set(map(v2.normalize,past_prompts))
    # New holdouts must also be distinct from *all* past training, not only selected rehearsal rows.
    max_sim=max(v2.similarity(x,y) for x in train_prompts+past_prompts for y in hold_prompts)
    assert max_sim < .75, "Check possible overlap"
    export=v2.export_sft(combined)
    assert len(export)==42 and all(r["completion"][0]["role"]=="assistant" and r["prompt"][-1]["role"]=="user" for r in export)
    files=("gpt-oss-dev3/train-dev3.jsonl","gpt-oss-dev3/holdout-dev3.jsonl",
           "gpt-oss-v1/train-v1.jsonl","gpt-oss-v1/holdout-v1.jsonl","gpt-oss-v2/train-v2.jsonl","gpt-oss-v2/holdout-v2.jsonl")
    return {"new_dialogues":len(train),"replay":len(replay),"sft_total":len(export),"new_holdout":len(holdout),
            "v2_regression_holdout":len(prior_holdout),"v1_regression_holdout":len(old_holdout),
            "replay_ids":[r["id"] for r in replay],"max_character_5gram_jaccard":round(max_sim,6),
            "exact_overlap":0,"sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
            "limitation":"Lexical checks do not prove semantic independence; public diagnostic only. No training or evaluation generated."},export
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-output",type=Path)
    parser.add_argument("--combined-holdout",type=Path,help="New and Dev.2 rubric holdouts for blind comparisons, never SFT data.")
    args=parser.parse_args()
    report,rows=audit()
    if args.sft_output:
        with args.sft_output.open("x",encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    if args.combined_holdout:
        with args.combined_holdout.open("x",encoding="utf-8") as f:
            for r in read("gpt-oss-dev3/holdout-dev3.jsonl")+read("gpt-oss-v2/holdout-v2.jsonl"):
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
