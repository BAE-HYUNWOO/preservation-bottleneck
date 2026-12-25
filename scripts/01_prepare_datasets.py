from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer
import pandas as pd
import json
import hashlib
import random

ROOT = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N = 250
MAX_TOKENS = 10

models = {
    "qwen": "Qwen3-4B",
    "llama": "Llama-3.2-3B-Instruct"
}

tokenizers = {
    k: Tokenizer.from_file(
        f"/root/rlads_models/{v}/tokenizer.json"
    )
    for k, v in models.items()
}

def refs(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, str):
        return [x] if x.strip() else []
    if isinstance(x, (list, tuple)):
        return [
            v for v in x
            if isinstance(v, str) and v.strip()
        ]
    return []

def load(p):
    if p.suffix == ".parquet":
        yield from pd.read_parquet(p).to_dict("records")
    elif p.suffix == ".jsonl":
        with p.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif p.suffix == ".json":
        yield from json.loads(p.read_text())["example"]

def normalize(ds, r):
    q = r["question"]
    ctx = ""
    sid = r.get("id", r.get("question_id", ""))

    if ds == "squad2":
        gold = refs(r["answers"]["text"])
        a = bool(gold)
        ctx = r["context"]

    elif ds == "repliqa":
        gold = refs(r["answer"])
        a = r["answer"].strip() != (
            "The answer is not found in the document."
        )
        ctx = r["document_extracted"]

    elif ds == "musique":
        a = r["answerable"]
        gold = refs(r["answer"]) + refs(r["answer_aliases"])
        ctx = "\n\n".join(
            p["title"] + "\n" + p["paragraph_text"]
            for p in r["paragraphs"]
        )

    elif ds == "selfaware":
        a = r["answerable"]
        gold = refs(r["answer"])

    elif ds == "kuq":
        a = not r["unknown"]
        gold = refs(r["answer"])

    elif ds == "falseqa":
        a = not r["should_abstain"]
        gold = refs(r["reference_answers"])

    elif ds == "crepe":
        a = r["labels"] == ["normal"]
        gold = refs(r["comment"]) if a else refs(r["corrections"])

    else:
        raise ValueError(ds)

    return q, ctx, bool(a), gold, str(sid)

def encode(text):
    result = {}
    for k, tok in tokenizers.items():
        e = tok.encode(text, add_special_tokens=False)
        result[k + "_tokens"] = e.tokens
        result[k + "_token_ids"] = e.ids
        result[k + "_token_count"] = len(e.ids)
    return result

selected = []
summary = []

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir():
        continue

    ds = folder.name
    if ds not in {
        "squad2", "repliqa", "musique",
        "selfaware", "kuq", "falseqa", "crepe"
    }:
        continue

    pools = {True: [], False: []}
    counts = Counter()
    seen = set()

    for p in sorted(folder.iterdir()):
        if p.suffix not in {".json", ".jsonl", ".parquet"}:
            continue

        print("[READ]", ds, p.name, flush=True)

        for r in load(p):
            q, ctx, a, gold, sid = normalize(ds, r)
            counts["raw_A" if a else "raw_U"] += 1

            key = hashlib.sha256(
                json.dumps([q, ctx], ensure_ascii=False).encode()
            ).hexdigest()

            if key in seen:
                counts["duplicate"] += 1
                continue

            seen.add(key)

            candidates = gold if a else ["ABSTAIN"]
            target = None

            for candidate in candidates:
                enc = encode(candidate)

                if all(
                    0 < enc[k + "_token_count"] <= MAX_TOKENS
                    for k in models
                ):
                    target = candidate
                    break

            if target is None:
                counts["excluded_A" if a else "excluded_U"] += 1
                continue

            pools[a].append({
                "id": f"{ds}_{key}",
                "benchmark": ds,
                "source_file": p.name,
                "source_id": sid,
                "context": ctx,
                "question": q,
                "answerable": a,
                "original_gold_answers": gold,
                "gold_answer": target,
                **enc
            })

    na, nu = len(pools[True]), len(pools[False])
    ready = min(na, nu) >= N

    # CREPE는 별도 분석용으로만 보존
    include = ready and ds != "crepe"

    if include:
        rng = random.Random(SEED)
        rows = (
            rng.sample(pools[True], N)
            + rng.sample(pools[False], N)
        )
        selected.extend(rows)

    summary.append({
        "benchmark": ds,
        "raw_A": counts["raw_A"],
        "raw_U": counts["raw_U"],
        "eligible_A": na,
        "eligible_U": nu,
        "excluded_A": counts["excluded_A"],
        "excluded_U": counts["excluded_U"],
        "duplicates": counts["duplicate"],
        "selected": 2 * N if include else 0
    })

    print(
        f"[DONE] {ds}: A={na}, U={nu}, "
        f"selected={2*N if include else 0}",
        flush=True
    )

report = pd.DataFrame(summary)
report.to_csv(OUT / "Dataset_Eligibility.csv", index=False)

print("\n===== FINAL SUMMARY =====")
print(report.to_string(index=False))

if selected:
    df = pd.DataFrame(selected)
    assert df["id"].is_unique
    df.to_parquet(OUT / "Final_Dataset.parquet", index=False)
    print("\nTOTAL SELECTED:", len(df))

print("COMPLETE")
