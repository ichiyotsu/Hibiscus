"""Offline Dev.4 data audit and export. Stdlib only; no training or network."""
from collections import Counter
from pathlib import Path
import argparse, hashlib, json, re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CATEGORIES = ("conversation", "empathy", "continuity", "long_memory", "control",
              "voice_text", "capability", "general")
REPLAY = ("code", "math", "tool_use", "uncertainty", "instruction", "safety")
TRAIN_PATHS = ("gpt-oss-v1/train-v1.jsonl", "gpt-oss-v2/train-v2.jsonl",
               "gpt-oss-dev3/train-dev3.jsonl", "gpt-oss-dev4/train-dev4.jsonl")
HOLD_PATHS = ("gpt-oss-v1/holdout-v1.jsonl", "gpt-oss-v2/holdout-v2.jsonl",
              "gpt-oss-dev3/holdout-dev3.jsonl", "gpt-oss-dev4/holdout-dev4.jsonl")

def need(condition, message):
    if not condition:
        raise ValueError(message)

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]

def normalize(text):
    return re.sub(r"[\W_]+", "", text.casefold())

def prompt_text(row):
    if "messages" not in row:
        return row["prompt"]
    return "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")

def grams(text):
    s = normalize(text)
    return {s[i:i+5] for i in range(max(1, len(s)-4))} if s else set()

def similarity(a, b):
    a, b = grams(a), grams(b)
    return len(a & b) / len(a | b) if a | b else 1.0

def validate_messages(messages, final):
    need(isinstance(messages, list) and bool(messages), "empty messages")
    for i, m in enumerate(messages):
        need(set(m) == {"role", "content"}, "unexpected message fields")
        need(m["role"] == ("user" if i % 2 == 0 else "assistant"), "invalid role sequence")
        c = m["content"]
        need(isinstance(c, str) and 0 < len(c.strip()) < 8192, "empty/oversized content")
        need(not re.search(r"<\|[^|>]+?\|>", c), "raw control token")
        # Dataset is original fiction; filter accidental credential/PII shapes as a secondary check.
        need(not re.search(r"(?i)(?:sk-[a-z0-9_-]{20,}|[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\d)1[3-9]\d{9}(?!\d))", c),
             "potential credential/contact")
    need(messages[-1]["role"] == final, "invalid final role")

def export_sft(rows):
    return [{"prompt":r["messages"][:-1], "completion":[r["messages"][-1]]} for r in rows]

def audit(root=ROOT):
    paths = {p: root/p for p in TRAIN_PATHS + HOLD_PATHS}
    train_groups = [read_jsonl(paths[p]) for p in TRAIN_PATHS]
    hold_groups = [read_jsonl(paths[p]) for p in HOLD_PATHS]
    previous_train = sum(train_groups[:3], [])
    new = train_groups[-1]
    previous_hold = sum(hold_groups[:3], [])
    hold = hold_groups[-1]
    need(Counter(x["category"] for x in new) == {k:8 for k in CATEGORIES}, "dev4 train imbalance")
    need(Counter(x["category"] for x in hold) == {k:3 for k in CATEGORIES}, "dev4 holdout imbalance")
    for rows, final in ((new,"assistant"), (hold,"user")):
        for r in rows:
            need(r["provenance"] == "original-fictional-dev4", "unapproved provenance")
            validate_messages(r["messages"], final)
            if final == "user":
                need(len(r["rubric"]) == 3 and all(isinstance(v,str) and v.strip() for v in r["rubric"]), "rubric")
    allrows = previous_train + new + previous_hold + hold
    need(len({r["id"] for r in allrows}) == len(allrows), "duplicate id")
    families = [r["family"] for r in allrows if "family" in r]
    need(len(set(families)) == len(families), "duplicate family")
    need(len({normalize(prompt_text(r)) for r in new}) == len(new), "duplicate dev4 train prompt")
    need(not ({normalize(prompt_text(r)) for r in new} &
              {normalize(prompt_text(r)) for r in previous_train}), "new prompt repeated prior train")
    train_norm = {normalize(prompt_text(r)) for r in previous_train+new}
    hold_norm = {normalize(prompt_text(r)) for r in previous_hold+hold}
    need(not train_norm & hold_norm, "cross split exact overlap")
    max_sim = max(similarity(prompt_text(a), prompt_text(b)) for a in previous_train+new for b in previous_hold+hold)
    need(max_sim < .75, "cross split lexical resemblance")
    replay = []
    for tag in REPLAY:
        eligible = [r for r in train_groups[1] if r["category"] == tag]
        need(len(eligible) >= 4, "missing rehearsal stratum")
        replay += eligible[:4]
    for tag in ("emotion", "continuity", "natural", "preference"):
        eligible = [r for r in train_groups[2] if r["category"] == tag]
        need(len(eligible) >= 2, "missing dialogue replay")
        replay += eligible[:2]
    rows = new + replay
    for r in rows: validate_messages(r["messages"], "assistant")
    sft = export_sft(rows)
    need(len(sft) == 96 and len({r["id"] for r in rows}) == 96, "unexpected SFT total")
    # Preserve old V1 separately because it uses keyword checks, not rubric.
    rubric_hold = hold + hold_groups[2] + hold_groups[1]
    result = {
        "status":"offline data validated only",
        "new_train":len(new),"rehearsal":len(replay),"sft_total":len(sft),
        "new_holdout":len(hold),"old_rubric_holdout":len(hold_groups[1])+len(hold_groups[2]),
        "old_keyword_holdout":len(hold_groups[0]),
        "new_multi_turn":sum(len(r["messages"])>=4 for r in new),
        "new_long_memory":sum(len(r["messages"])>=6 for r in new),
        "exact_overlap":0,"max_character_5gram_jaccard":round(max_sim,6),
        "train_by_category":dict(Counter(r["category"] for r in new)),
        "holdout_by_category":dict(Counter(r["category"] for r in hold)),
        "replay_ids":[r["id"] for r in replay],
        "sha256":{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
        "limitation":"Public diagnostics; lexical overlap is not semantic independence; no model evaluated."
    }
    return result, sft, rubric_hold

def write_new(path, rows):
    with Path(path).open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-output", type=Path)
    parser.add_argument("--holdout-output", type=Path)
    args = parser.parse_args()
    result, sft, hold = audit()
    if args.sft_output: write_new(args.sft_output,sft)
    if args.holdout_output: write_new(args.holdout_output,hold)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
