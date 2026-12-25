import json
import hashlib
import html
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tokenizers import Tokenizer
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
ROOT = Path("data")
OUT = ROOT / "splits"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    ROOT / "processed/Final_Dataset_v4.parquet"
).reset_index(drop=True)

def norm(s):
    return " ".join(
        html.unescape(str(s)).replace("_", " ").casefold().split()
    )

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def read_raw(p):
    if p.suffix == ".parquet":
        yield from pd.read_parquet(p).to_dict("records")
    elif p.suffix == ".jsonl":
        with p.open() as f:
            for line in f:
                yield json.loads(line)

# 1. Recover original source identifiers
metadata = {}

for ds, subset in df.groupby("benchmark"):
    print("[RECOVER]", ds, flush=True)

    for filename, rows in subset.groupby("source_file"):
        wanted = set(rows.source_id.astype(str))
        path = ROOT / "raw" / ds / filename

        for r in read_raw(path):
            sid = str(
                r["question_id"] if ds == "repliqa"
                else r["id"]
            )

            if sid not in wanted:
                continue

            if ds == "squad2":
                keys = ["wiki:" + norm(r["title"])]
                question = r["question"]

            elif ds == "repliqa":
                keys = ["repliqa:" + str(r["document_id"])]
                question = r["question"]

            elif ds == "musique":
                keys = []

                for p in r["paragraphs"]:
                    keys.append("wiki:" + norm(p["title"]))
                    keys.append(
                        "paragraph:" +
                        digest(norm(p["paragraph_text"]))
                    )

                question = r["question"]

            elif ds == "nq":
                keys = [
                    "wiki:" + norm(r["document"]["title"])
                ]
                question = r["question"]["text"]

            metadata[(ds, filename, sid)] = {
                "keys": sorted(set(keys)),
                "question": question
            }

# 2. Build connected leakage groups
parent = list(range(len(df)))

def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

def union(a, b):
    a, b = find(a), find(b)
    if a != b:
        parent[max(a,b)] = min(a,b)

owners = {}
all_keys = []
context_ids = []
source_keys = []

for i, r in df.iterrows():
    meta = metadata[
        (r.benchmark, r.source_file, str(r.source_id))
    ]

    assert norm(meta["question"]) == norm(r.question)

    context_id = digest(norm(r.context))

    keys = set(meta["keys"])
    keys.add("context:" + context_id)
    keys.add("question:" + digest(norm(r.question)))

    for key in keys:
        if key in owners:
            union(i, owners[key])
        else:
            owners[key] = i

    context_ids.append(context_id)
    source_keys.append(meta["keys"])
    all_keys.append(keys)

df["context_id"] = context_ids
df["source_context_ids"] = source_keys
df["group_id"] = [
    f"G{find(i):05d}" for i in range(len(df))
]

df["stratum"] = (
    df.benchmark + "_" +
    df.answerable.map({True:"A", False:"U"})
)

print("\n===== GROUP STATISTICS =====")
print(df.groupby("group_id").size().describe())
print("GROUPS:", df.group_id.nunique())

# 3. Choose balanced group-aware splits
def best_holdout(frame, n_splits, seed):
    target = (
        frame.stratum.value_counts().sort_index()
        / n_splits
    )

    best = None

    for offset in range(30):
        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed + offset
        )

        for tr, te in cv.split(
            frame,
            frame.stratum,
            frame.group_id
        ):
            actual = (
                frame.iloc[te].stratum.value_counts()
                .reindex(target.index, fill_value=0)
            )

            score = float(
                ((actual-target)**2 /
                 target.clip(lower=1)).sum()
            )

            if best is None or score < best[0]:
                best = (score, tr, te)

    return best[1], best[2]

# Fixed Test: approximately 20%
dev_idx, test_idx = best_holdout(df, 5, SEED)

dev = df.iloc[dev_idx].copy()

# Validation: approximately 25% of development data
train_rel, valid_rel = best_holdout(dev, 4, SEED)

df["split"] = ""
df.loc[dev.index[train_rel], "split"] = "Train"
df.loc[dev.index[valid_rel], "split"] = "Validation"
df.loc[df.index[test_idx], "split"] = "Test"

# 4. Three-fold CV inside Train + Validation
df["cv_fold"] = -1
dev = df[df.split != "Test"].copy()

target = dev.stratum.value_counts().sort_index() / 3
best = None

for offset in range(30):
    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED + offset
    )

    folds = list(cv.split(
        dev, dev.stratum, dev.group_id
    ))

    score = 0.0

    for _, va in folds:
        actual = (
            dev.iloc[va].stratum.value_counts()
            .reindex(target.index, fill_value=0)
        )
        score += float(
            ((actual-target)**2 /
             target.clip(lower=1)).sum()
        )

    if best is None or score < best[0]:
        best = (score, folds)

for fold, (_, va) in enumerate(best[1], 1):
    df.loc[dev.index[va], "cv_fold"] = fold

# 5. Strict leakage checks
assert len(df) == 2000
assert df.id.is_unique
assert df.split.isin(
    ["Train", "Validation", "Test"]
).all()

assert df.groupby("group_id").split.nunique().max() == 1
assert df.groupby("context_id").split.nunique().max() == 1

dev = df[df.split != "Test"]

assert dev.groupby("group_id").cv_fold.nunique().max() == 1
assert dev.groupby("context_id").cv_fold.nunique().max() == 1
assert dev.cv_fold.isin([1,2,3]).all()
assert (df.loc[df.split=="Test", "cv_fold"] == -1).all()

for key in owners:
    indices = [
        i for i, keys in enumerate(all_keys)
        if key in keys
    ]

    assert df.iloc[indices].split.nunique() == 1

    cv_rows = df.iloc[indices]
    cv_rows = cv_rows[cv_rows.split != "Test"]

    assert cv_rows.cv_fold.nunique() <= 1

print("[PASS] Context / document / question leakage: 0")

# 6. Tokenization audit
models = {
    "qwen": "Qwen3-4B",
    "llama": "Llama-3.2-3B-Instruct"
}

for k, model in models.items():
    tok = Tokenizer.from_file(
        f"/root/rlads_models/{model}/tokenizer.json"
    )

    for col in ["context", "question", "gold_answer"]:
        print("[TOKENIZE]", k, col, flush=True)

        lengths = []
        token_lists = []
        id_lists = []

        for text in df[col]:
            e = tok.encode(
                str(text), add_special_tokens=False
            )
            lengths.append(len(e.ids))

            if col != "context":
                token_lists.append(e.tokens)
                id_lists.append(e.ids)

        df[f"{k}_{col}_length"] = lengths

        if col != "context":
            df[f"{k}_{col}_tokens"] = token_lists
            df[f"{k}_{col}_token_ids"] = id_lists

    assert df[f"{k}_gold_answer_length"].between(1,10).all()

    assert (
        df[f"{k}_gold_answer_length"]
        == df[f"{k}_token_count"]
    ).all()

# 7. Save master dataset and split manifests
df.to_parquet(
    OUT / "Final_Dataset.parquet", index=False
)

manifest_cols = [
    "id", "benchmark", "answerable",
    "context_id", "group_id", "split", "cv_fold"
]

for split in ["Train", "Validation", "Test"]:
    df.loc[df.split == split, manifest_cols].to_csv(
        OUT / f"{split}.csv", index=False
    )

for fold in [1,2,3]:
    train = df[
        (df.split != "Test") & (df.cv_fold != fold)
    ]
    valid = df[df.cv_fold == fold]

    assert not set(train.group_id) & set(valid.group_id)

    train[manifest_cols].to_csv(
        OUT / f"CV{fold}_Train.csv", index=False
    )
    valid[manifest_cols].to_csv(
        OUT / f"CV{fold}_Validation.csv", index=False
    )

# 8. Single human-readable review CSV
cols = [
    "benchmark", "id", "source_id", "source_file",
    "context_id", "source_context_ids", "group_id",
    "answerable", "split", "cv_fold",
    "question", "gold_answer", "original_gold_answers",
    "qwen_gold_answer_tokens",
    "qwen_gold_answer_token_ids",
    "qwen_gold_answer_length",
    "llama_gold_answer_tokens",
    "llama_gold_answer_token_ids",
    "llama_gold_answer_length",
    "qwen_question_tokens",
    "qwen_question_token_ids",
    "qwen_question_length",
    "llama_question_tokens",
    "llama_question_token_ids",
    "llama_question_length",
    "qwen_context_length", "llama_context_length",
    "context"
]

review = df[cols].copy()

def serialize(x):
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return json.dumps(x, ensure_ascii=False)
    return x

for c in review.columns:
    review[c] = review[c].map(serialize)

review = review.sort_values(
    ["benchmark", "split", "answerable", "id"]
)

review.to_csv(
    "/root/autodl-tmp/Final_Dataset_Review.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = pd.crosstab(
    [df.benchmark, df.answerable], df.split
)

cv_summary = pd.crosstab(
    [dev.benchmark, dev.answerable], dev.cv_fold
)

summary.to_csv(OUT / "Split_Summary.csv")
cv_summary.to_csv(OUT / "CV_Summary.csv")

print("\n===== FIXED SPLIT =====")
print(summary)
print("\n===== CV VALIDATION FOLDS =====")
print(cv_summary)
print("\nTOTAL:", len(df))
print("REVIEW: /root/autodl-tmp/Final_Dataset_Review.csv")
print("COMPLETE")
