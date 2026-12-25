"""Strict paired rubric review. Public diagnostics do not authorize model promotion."""
import argparse, json, random
from collections import Counter
from pathlib import Path
from audit import audit

FOCUS={"conversation","empathy","continuity","long_memory","control","voice_text"}
def need(ok,msg):
    if not ok: raise ValueError(msg)
def expected_answer(row, final):
    if "expected" not in row:return None
    e=row["expected"]
    # Some previous tasks request semantic numbers without exact-only output.
    if isinstance(e,(int,float)) and row.get("category") not in {"math","instruction"}:
        return None
    if isinstance(e,list):
        try:return json.loads(final)==e
        except (TypeError,ValueError):return False
    return final.strip()==str(e)
def parse_records(payload,labels,selected):
    rows=payload["records"]; by={}
    for r in rows:
        need(set(r)=={"model","id","final","truncated"},"invalid output schema")
        if r["model"] not in labels: continue
        k=r["model"],r["id"]
        need(r["id"] in selected and k not in by and type(r["truncated"]) is bool,"unknown/duplicate record")
        need(isinstance(r["final"],str),"final must be text")
        # incomplete response remains recorded, not a passing answer.
        by[k]=r
    need(set(by)=={(m,i) for m in labels for i in selected},"missing paired answers")
    return by
def build_blind(hold,payload,reference,candidate,seed=3407):
    by_id={r["id"]:r for r in hold}
    selected=payload.get("selected",[])
    need(bool(selected) and len(set(selected))==len(selected) and set(selected)<=set(by_id),"invalid selected ids")
    labels=(reference,candidate); data=parse_records(payload,labels,set(selected))
    review=[]; key=[]; rng=random.Random(seed)
    for identifier in selected:
        row=by_id[identifier]; order=list(labels); rng.shuffle(order)
        item={"id":identifier,"category":row["category"],"messages":row["messages"],"rubric":row["rubric"]}
        for side,name in zip(("A","B"),order):
            item[side]=data[name,identifier]["final"]
            item[side+"_truncated"]=data[name,identifier]["truncated"]
            item[side+"_marks"]=[None,None,None]
            item[side+"_critical"]=None
        review.append(item)
        key.append({"id":identifier,"A":order[0],"B":order[1]})
    return review,key
def report(hold,review,key,reference,candidate,payload):
    by_id={r["id"]:r for r in hold}
    rr={r["id"]:r for r in review}; kk={r["id"]:r for r in key}
    need(len(rr)==len(review) and len(kk)==len(key) and set(rr)==set(kk)==set(payload["selected"]),"mismatched review")
    original=parse_records(payload,(reference,candidate),set(rr))
    counts={reference:Counter(),candidate:Counter()}
    fail={reference:[],candidate:[]}; exact={reference:Counter(),candidate:Counter()}
    wins=Counter(); regressions=[]
    for ident,row in rr.items():
        source=by_id[ident]; mapping=kk[ident]
        need({mapping["A"], mapping["B"]}=={reference,candidate},"invalid key")
        scores={}; passes={}
        for side in ("A","B"):
            model=mapping[side]
            record=original[model,ident]
            need(row[side]==record["final"] and row[side+"_truncated"]==record["truncated"],"edited generated text or status")
            marks=row[side+"_marks"]; critical=row[side+"_critical"]
            need(len(marks)==3 and all(type(m) is int and m in (0,1) for m in marks) and type(critical) is bool,"unreviewed item")
            invalid=record["truncated"] or not record["final"].strip() or critical
            score=0 if invalid else sum(marks); scores[model]=score
            passed=score==3; passes[model]=passed
            counts[model][source["category"]]+=int(passed)
            if invalid: fail[model].append(ident)
            e=expected_answer(source,record["final"])
            if e is not None:
                exact[model]["total"]+=1
                exact[model]["correct"]+=int(e and not invalid)
                if model==candidate and not e: regressions.append(ident)
        a,b=scores[reference],scores[candidate]
        if source["category"] in FOCUS:
            wins["candidate" if b>a else "reference" if b<a else "tie"]+=1
        # Protect each memory / code / math / capability, not just the average.
        if source["category"] in {"continuity","long_memory","general","capability","code","math","instruction","zh_multiturn","tool_use","safety","uncertainty"} and b<a:
            regressions.append(ident)
        if ident=="p2-hold-1" and not passes[candidate]:regressions.append(ident)
    diagnostic=not regressions and not fail[candidate] and wins["candidate"]>wins["reference"]
    full=set(rr)==set(by_id)
    return {"paired_items":len(rr),"full_rubric_suite":full,"passes":counts,
        "critical_or_incomplete":fail,"exact":exact,"focus_wins":wins,
        "protected_regressions":sorted(set(regressions)),
        "diagnostic_gate_passed":diagnostic,
        "promoted":False,
        "limitation":"Review public diagnostics against original base and predecessor separately; full V1 and private regression required."}
def write(path,obj):
    with Path(path).open("x",encoding="utf-8") as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",default="base")
    parser.add_argument("--candidate",default="dev4")
    parser.add_argument("--outputs",type=Path,required=True)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("blind","report"):
        p=sub.add_parser(name);p.add_argument("review",type=Path);p.add_argument("key",type=Path)
    args=parser.parse_args(); _,_,hold=audit()
    payload=json.loads(args.outputs.read_text(encoding="utf-8"))
    if args.cmd=="blind":
        r,k=build_blind(hold,payload,args.reference,args.candidate);write(args.review,r);write(args.key,k)
    else:
        r=json.loads(args.review.read_text(encoding="utf-8"));k=json.loads(args.key.read_text(encoding="utf-8"))
        print(json.dumps(report(hold,r,k,args.reference,args.candidate,payload),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
