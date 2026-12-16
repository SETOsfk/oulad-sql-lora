"""How close is each eval question to the training data, and does LoRA only win where it is close?

python overlap.py   (needs data/train.pairs.jsonl and results/*.jsonl)
A query 'skeleton' replaces every literal with ? and lowercases, so the same template with other values matches.
"""
import difflib, json, re
from pathlib import Path


def skeleton(sql):
    s = re.sub(r"'[^']*'", "?", sql)
    s = re.sub(r"\b\d+(\.\d+)?\b", "?", s)
    return re.sub(r"\s+", " ", s).strip().rstrip(";").lower()


train = [json.loads(l) for l in open("data/train.pairs.jsonl", encoding="utf-8")]
train_sk = {skeleton(t["sql"]) for t in train}
train_q = [t["question"].lower() for t in train]
rows = []
for split in ("dev", "holdout"):
    def load(cfg, name):
        f = Path("results") / f"{'' if split == 'dev' else split + '_'}{cfg}__{name}.jsonl"
        return {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8"))}
    base, lora = load("ddl", "coder15b_base"), load("ddl", "coder15b_lora")
    for i, r in lora.items():
        seen = skeleton(r["gold_sql"]) in train_sk
        sim = max(difflib.SequenceMatcher(None, r["question"].lower(), t).ratio() for t in train_q)
        rows.append(dict(split=split, id=i, seen=seen, sim=round(sim, 2), base=base[i]["ex"], lora=r["ex"]))
Path("results/overlap.json").write_text(json.dumps(rows, indent=1))
print("| set | gold SQL shape in training data | n | base EX | LoRA EX |\n|---|---|---|---|---|")
for split in ("dev", "holdout"):
    for seen in (True, False):
        g = [r for r in rows if r["split"] == split and r["seen"] == seen]
        if g:
            print(f"| {split} | {'yes' if seen else 'no'} | {len(g)} | {sum(r['base'] for r in g)} | {sum(r['lora'] for r in g)} |")
for split in ("dev", "holdout"):
    g = [r["sim"] for r in rows if r["split"] == split]
    print(f"{split}: mean nearest-question similarity {sum(g) / len(g):.2f}")
