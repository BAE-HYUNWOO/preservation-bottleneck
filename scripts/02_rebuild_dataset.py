import json
import re
import hashlib
import random
import pandas as pd
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

OUT = Path("data/processed")
REC = OUT / "context_recovery"
rng = random.Random(42)

toks = {
    k: Tokenizer.from_file(
        f"/root/rlads_models/{m}/tokenizer.json"
    )
    for k, m in {
        "qwen": "Qwen3-4B",
        "llama": "Llama-3.2-3B-Instruct"
    }.items()
}

# Conservative context-dependency screening
pattern = re.compile(
    r"\b(he|she|they|him|her|them|his|their|"
    r"this|these|those|it|its|there|former|latter)\b"
    r"|(?:the|this) (?:passage|text|article|paragraph)"
    r"|mentioned above|according to the passage",
    re.I
)

def refs(x):
    return [x] if isinstance(x, str) else (x or [])

def encode(text):
    result = {}
    for k, tok in toks.items():
        e = tok.encode(text, add_special_tokens=False)
        if not 0 < len(e.ids) <= 10:
            return None
        result[k+"_tokens"] = e.tokens
        result[k+"_token_ids"] = e.ids
        result[k+"_token_count"] = len(e.ids)
    return result

base = pd.read_parquet(OUT / "Final_Dataset.parquet")
base = base[~base.benchmark.isin(
    ["selfaware", "kuq", "nq", "crepe"]
)]
selected = base.to_dict("records")

for ds in ["selfaware", "kuq"]:
    pools = {True: [], False: []}
    counts = Counter()
    seen = set()

    with (REC / f"{ds}_all_recovered.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            a = bool(
                r["answerable"] if ds == "selfaware"
                else not r["unknown"]
            )
            q = r["question"]
            counts["raw_A" if a else "raw_U"] += 1

            if a and r["recovery_status"] != "matched":
                counts["unmatched_A"] += 1
                continue

            # Apply identical question filter to A and U.
            if pattern.search(q):
                counts["context_dependent_A" if a
                       else "context_dependent_U"] += 1
                continue

            golds = refs(r.get("answer"))
            target = None

            for g in golds if a else ["ABSTAIN"]:
                enc = encode(g)
                if enc is not None:
                    target = g
                    break

            if target is None:
                counts["token_excluded"] += 1
                continue

            key = " ".join(q.casefold().split())
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)

            uid = hashlib.sha256(key.encode()).hexdigest()

            pools[a].append({
                "id": f"{ds}_{uid}",
                "benchmark": ds,
                "source_id": str(r.get(
                    "question_id", r.get("id", "")
                )),
                "source_file": f"{ds}_all_recovered.jsonl",
                "question": q,
                "context": "",
                "answerable": a,
                "original_gold_answers": golds,
                "gold_answer": target,
                **enc
            })

    print(ds, dict(counts))
    print("ELIGIBLE:", {
        "A": len(pools[True]),
        "U": len(pools[False])
    })

    assert min(map(len, pools.values())) >= 250, ds

    selected.extend(rng.sample(pools[True], 250))
    selected.extend(rng.sample(pools[False], 250))

with (OUT / "nq/selected.jsonl").open() as f:
    selected.extend(json.loads(line) for line in f)

df = pd.DataFrame(selected)

assert df.id.is_unique
assert len(df) == 3500
assert df.benchmark.nunique() == 7

summary = df.groupby(
    ["benchmark", "answerable"]
).size().unstack(fill_value=0)

assert (summary == 250).all().all()

for k in toks:
    assert df[k+"_token_count"].between(1, 10).all()

assert (
    df.loc[~df.answerable, "gold_answer"] == "ABSTAIN"
).all()

df.to_parquet(
    OUT / "Final_Dataset_v2.parquet", index=False
)
summary.to_csv(OUT / "Final_Dataset_v2_Summary.csv")

print("\n===== FINAL SUMMARY =====")
print(summary)
print("TOTAL:", len(df))
print("COMPLETE")
