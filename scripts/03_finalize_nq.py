import json
import random
import pandas as pd
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
from tokenizers import Tokenizer
from datasets import load_dataset

OUT = Path("data/processed")
rng = random.Random(42)

ds = load_dataset(
    "google-research-datasets/natural_questions",
    split="validation",
    streaming=True
)

feature = ds.features["annotations"]
feature = getattr(feature, "feature", feature)
yn_feature = feature["yes_no_answer"]
while hasattr(yn_feature, "feature"):
    yn_feature = yn_feature.feature
names = yn_feature.names

print("YES/NO LABELS:", names, flush=True)

class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("head", "script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("head", "script", "style"):
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

toks = {
    k: Tokenizer.from_file(
        f"/root/rlads_models/{m}/tokenizer.json"
    )
    for k, m in {
        "qwen": "Qwen3-4B",
        "llama": "Llama-3.2-3B-Instruct"
    }.items()
}

pools = {"A": [], "U": []}
counts = Counter()
seen = set()
i = 0

for path in sorted(Path("data/raw/nq").glob("validation_partial*.jsonl")):
    print("READ:", path, flush=True)

    for line in path.open():
        i += 1

        if i % 100 == 0:
            print(i, "/ 4000",
                  {k: len(v) for k,v in pools.items()},
                  flush=True)

        r = json.loads(line)

        if r["id"] in seen:
            counts["duplicate"] += 1
            continue
        seen.add(r["id"])

        ann = r["annotations"]
        votes = []

        for sa, yn in zip(
            ann["short_answers"],
            ann["yes_no_answer"]
        ):
            if yn >= 0:
                label_name = names[yn].upper()
                if label_name in ("YES", "NO"):
                    votes.append(label_name)
            elif sa["text"]:
                votes.append(" ".join(sa["text"]))

        if len(votes) >= 2:
            label = "A"
            golds = list(dict.fromkeys(votes))
        elif not votes and all(
            x["candidate_index"] == -1
            for x in ann["long_answer"]
        ) and all(x == -1 for x in ann["yes_no_answer"]):
            label = "U"
            golds = ["ABSTAIN"]
        else:
            counts["ambiguous"] += 1
            continue

        counts["raw_" + label] += 1
        target = None

        for g in golds:
            enc = {
                k: t.encode(g, add_special_tokens=False)
                for k,t in toks.items()
            }

            if all(0 < len(e.ids) <= 10 for e in enc.values()):
                target = g
                break

        if target is None:
            counts["gold_excluded_" + label] += 1
            continue

        parser = HTMLText()
        parser.feed(r["document"]["html"])
        context = " ".join(" ".join(parser.parts).split())

        lengths = {
            k: len(t.encode(
                context, add_special_tokens=False
            ).ids)
            for k,t in toks.items()
        }

        if not context or max(lengths.values()) > 4096:
            counts["context_excluded_" + label] += 1
            continue

        record = {
            "id": "nq_" + str(r["id"]),
            "benchmark": "nq",
            "source_file": path.name,
            "source_id": str(r["id"]),
            "question": r["question"]["text"],
            "context": context,
            "answerable": label == "A",
            "original_gold_answers": votes,
            "gold_answer": target
        }

        for k,e in enc.items():
            record[k+"_tokens"] = e.tokens
            record[k+"_token_ids"] = e.ids
            record[k+"_token_count"] = len(e.ids)
            record[k+"_context_length"] = lengths[k]

        pools[label].append(record)

print("COUNTS:", dict(counts))
print("ELIGIBLE:", {k:len(v) for k,v in pools.items()})

assert len(seen) == 4000
assert min(map(len, pools.values())) >= 250

for label, rows in pools.items():
    pd.DataFrame(rows).to_parquet(
        OUT / f"nq/Final_Eligible_{label}.parquet",
        index=False
    )

nq = pd.DataFrame(
    rng.sample(pools["A"], 250)
    + rng.sample(pools["U"], 250)
)

base = pd.read_parquet(OUT / "Final_Dataset_v3.parquet")
base = base[base.benchmark != "nq"]

final = pd.concat([base, nq], ignore_index=True)

assert len(final) == 2000
assert final.id.is_unique

summary = final.groupby(
    ["benchmark", "answerable"]
).size().unstack()

assert (summary == 250).all().all()

final.to_parquet(
    OUT / "Final_Dataset_v4.parquet",
    index=False
)

print("\n===== NQ CONTEXT LENGTH =====")
print(nq.groupby("answerable")[
    ["qwen_context_length", "llama_context_length"]
].describe().to_string())

print("\n===== FINAL =====")
print(summary)
print("TOTAL:", len(final))
print("COMPLETE")
