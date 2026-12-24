"""Blind review of generated final answers only. No generation or code execution."""
import argparse
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "gpt-oss-v2"))
from review import make_blind, report, save_new, exact_check
from audit import read_jsonl

def rows():
    return read_jsonl(HERE / "holdout-dev3.jsonl") + read_jsonl(ROOT / "gpt-oss-v2/holdout-v2.jsonl")

def gate(holdout, reviewed, keys):
    """The reference is the frozen base or predecessor, never selected after evaluation."""
    assert len(reviewed) == len(keys) == len(holdout)
    result = report(holdout, reviewed, keys)
    by_id = {r["id"]:r for r in reviewed}
    key_by_id = {r["id"]:r for r in keys}
    focus = {"emotion","continuity","natural","preference"}
    focus_wins=focus_losses=0
    regressions=[]
    for row in holdout:
        identifier=row["id"]; review=by_id[identifier]; key=key_by_id[identifier]
        sides={model:side for side, model in key.items() if side in {"A","B"}}
        ref, candidate = sides["base"], sides["adapter"]
        before, after = sum(review[ref+"_rubric"]), sum(review[candidate+"_rubric"])
        bcrit, acrit = review[ref+"_critical_failure"], review[candidate+"_critical_failure"]
        if row["category"] in focus:
            focus_wins += (after > before and not acrit)
            focus_losses += (after < before or (acrit and not bcrit))
        # Stronger than aggregate passes: no per-item loss in preserved capabilities,
        # and the previously observed budget-retention failure must be fixed.
        if row["category"] not in focus or identifier in {"d3-hold-04","d3-hold-05","d3-hold-06"}:
            old_exact=exact_check(row, review[ref]); new_exact=exact_check(row, review[candidate])
            if after < before or (old_exact is True and new_exact is not True):
                regressions.append(identifier)
        if identifier=="p2-hold-1" and (after != 3 or acrit):
            regressions.append(identifier)
    result["focus_pair_wins"]=focus_wins
    result["focus_pair_losses"]=focus_losses
    result["protected_item_regressions"]=sorted(set(regressions))
    result["pilot_gate_passed"]=bool(result["pilot_gate_passed"] and not regressions and focus_wins>focus_losses)
    result["limitations"]="30 publicly inspectable diagnostic prompts, not a production benchmark. Independently review complete final answers; separately score Dev.1 holdout and actual code behavior with safe reviewed tests."
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(required=True,dest="cmd")
    make=sub.add_parser("blind")
    for name in ("reference","candidate","review","key"): make.add_argument(name,type=Path)
    score=sub.add_parser("report")
    for name in ("review","key"): score.add_argument(name,type=Path)
    args=ap.parse_args(); holdout=rows()
    if args.cmd=="blind":
        pairs,keys=make_blind(holdout,read_jsonl(args.reference),read_jsonl(args.candidate))
        save_new(args.review,pairs);save_new(args.key,keys)
        print("Blind file created; keep identity mapping hidden while reviewing.")
    else:
        print(json.dumps(gate(holdout,json.loads(args.review.read_text()),json.loads(args.key.read_text())),
                         ensure_ascii=False,indent=2))
if __name__=="__main__": main()
