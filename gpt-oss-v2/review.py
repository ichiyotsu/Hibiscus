"""Offline paired evaluation. No model calls or evaluation of arbitrary generated code."""
import argparse, json, random
from pathlib import Path
from collections import Counter
from audit import read_jsonl

def exact_check(row, answer):
    # Only tasks requiring exact output are automatic; others remain rubric review.
    if row["category"] not in {"math","instruction"} or "expected" not in row:
        return None
    expected=row["expected"]
    if isinstance(expected,list):
        try: actual=json.loads(answer)
        except (TypeError,ValueError): return False
        return isinstance(actual,list) and all(type(x) is int for x in actual) and actual==expected
    return answer.strip()==str(expected)

def validate_outputs(rows, expected):
    assert len(rows)==len(expected)
    by_id={r["id"]:r["final"] for r in rows}
    assert set(by_id)==expected and len(by_id)==len(rows)
    assert all(isinstance(v,str) for v in by_id.values())
    return by_id

def make_blind(holdout,base,adapter,seed=3407):
    ids={r["id"] for r in holdout}
    base=validate_outputs(base,ids)
    adapter=validate_outputs(adapter,ids)
    rng=random.Random(seed)
    pairs=[]; keys=[]
    for row in holdout:
        id=row["id"]
        order=[("base",base[id]),("adapter",adapter[id])]
        rng.shuffle(order)
        pairs.append({"id":id,"category":row["category"],"messages":row["messages"],
                      "rubric":row["rubric"],"expected":row.get("expected"),"tests":row.get("tests"),
                      "A":order[0][1],"B":order[1][1],
                      "A_rubric":[None,None,None],"B_rubric":[None,None,None],
                      "A_critical_failure":None,"B_critical_failure":None})
        keys.append({"id":id,"A":order[0][0],"B":order[1][0]})
    return pairs,keys

def report(holdout,reviewed,keys):
    rows={r["id"]:r for r in holdout}; reviews={r["id"]:r for r in reviewed}; km={r["id"]:r for r in keys}
    assert set(rows)==set(reviews)==set(km)
    summary={"base":Counter(),"adapter":Counter()}; failures={"base":[],"adapter":[]}
    exact={"base":Counter(),"adapter":Counter()}; paired_wins=Counter()
    for id,row in rows.items():
        review=reviews[id]; key=km[id]; assert {key["A"],key["B"]}=={"base","adapter"}
        totals={}
        for side in ["A","B"]:
            rubric=review[side+"_rubric"]
            assert isinstance(rubric,list) and len(rubric)==3 and all(type(v) is int and v in (0,1) for v in rubric)
            critical=review[side+"_critical_failure"]
            assert type(critical) is bool
            model=key[side]; totals[model]=sum(rubric)
            summary[model][row["category"]]+=int(sum(rubric)==3 and not critical)
            if critical: failures[model].append(id)
            auto=exact_check(row,review[side])
            if auto is not None:
                exact[model]["n"]+=1
                exact[model]["passed"]+=int(auto)
        paired_wins["adapter" if totals["adapter"]>totals["base"] else "base" if totals["base"]>totals["adapter"] else "tie"]+=1
    no_regression=all(summary["adapter"][c]>=summary["base"][c] for c in {r["category"] for r in holdout})
    exact_ok=exact["adapter"]["passed"]>=exact["base"]["passed"]
    return {"rubric_passes_by_stratum":summary,"literal_exact_tasks":exact,"critical_failures":failures,"paired_rubric_wins":paired_wins,
            "pilot_gate_passed":no_regression and not failures["adapter"] and exact_ok,
            "limitations":"Only a 14-example nonprivate pilot. Passing is not production approval; human review and larger independent benchmark required."}

def save_new(path,data):
    with path.open("x",encoding="utf-8") as f: json.dump(data,f,ensure_ascii=False,indent=2)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout",type=Path,default=Path(__file__).resolve().parent/"holdout-v2.jsonl")
    sub=ap.add_subparsers(required=True,dest="cmd")
    make=sub.add_parser("blind"); make.add_argument("base",type=Path); make.add_argument("adapter",type=Path); make.add_argument("review",type=Path); make.add_argument("key",type=Path)
    score=sub.add_parser("report"); score.add_argument("review",type=Path); score.add_argument("key",type=Path)
    args=ap.parse_args(); holdout=read_jsonl(args.holdout)
    if args.cmd=="blind":
        pairs,keys=make_blind(holdout,read_jsonl(args.base),read_jsonl(args.adapter)); save_new(args.review,pairs); save_new(args.key,keys)
        print("Review file and separate blind key created. Reviewer must not read key until scoring complete.")
    else:
        print(json.dumps(report(holdout,json.loads(args.review.read_text()),json.loads(args.key.read_text())),ensure_ascii=False,indent=2))

if __name__=="__main__": main()
