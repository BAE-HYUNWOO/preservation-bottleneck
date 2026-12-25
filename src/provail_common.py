"""Shared, immutable dataset and experiment contract."""
import hashlib, json, math, re, time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": ("Qwen3-4B", 36, 2560, 9),
    "llama": ("Llama-3.2-3B-Instruct", 28, 3072, 5),
}
BENCHMARKS = ("musique", "nq", "repliqa", "squad2")
INSTRUCTION = ("Answer the question based only on the provided context.\n"
               "If the question cannot be answered from the context, respond with ABSTAIN.\n"
               "Provide only a concise answer without explanation.")
VERSION = "provail-baseline-v1"
JUDGE = "deepseek/deepseek-v4.1-flash-1017"
MAX_NEW = 64

def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()

def list_value(x):
    if x is None: return []
    if hasattr(x, "tolist"): x = x.tolist()
    if isinstance(x, str):
        if not x.strip(): return []
        try: x = json.loads(x)
        except json.JSONDecodeError: return [x]
    if isinstance(x, (list, tuple)): return list(x)
    if isinstance(x, float) and math.isnan(x): return []
    if isinstance(x, str): return [x]
    raise ValueError("Unexpected list field")

def normalize(s):
    return " ".join(s.casefold().split())

def user_content(r):
    return INSTRUCTION + "\n\nContext:\n" + r["context"] + "\n\nQuestion:\n" + r["question"].strip()

def load_rows(root=ROOT, path=None):
    import pandas as pd
    root = Path(root)
    path = Path(path) if path else root / "data/splits/Final_Dataset.parquet"
    if not path.is_file():
        # Allow only a uniquely identifiable split-bearing final file.
        candidates = []
        for p in sorted((root / "data").rglob("*.parquet")):
            if "final" not in p.name.lower(): continue
            import pyarrow.parquet as pq
            if {"split", "cv_fold", "group_id", "context_id", "gold_answer"} <= set(pq.ParquetFile(p).schema_arrow.names):
                candidates.append(p)
        if len(candidates) != 1:
            raise FileNotFoundError(f"Set DATASET_PATH explicitly; split-bearing candidates: {candidates}")
        path = candidates[0]
    d = pd.read_parquet(path)
    required = {"id","benchmark","context","question","answerable","gold_answer",
                "original_gold_answers","split","cv_fold","context_id","group_id"}
    assert required <= set(d), f"Missing columns: {required-set(d)}"
    assert len(d) == 2000 and d.id.is_unique
    assert not d[list(required-{"original_gold_answers"})].isna().any().any()
    rows = []
    for r in d.to_dict("records"):
        a = r["answerable"]
        if str(a).lower() not in ("true","false","0","1"): raise ValueError("Invalid answerable")
        r = {k:r[k] for k in required}
        r["answerable"] = str(a).lower() in ("true","1")
        r["cv_fold"] = int(r["cv_fold"])
        for k in required-{"answerable","cv_fold","original_gold_answers"}:
            assert isinstance(r[k], str) and r[k].strip(), k
        r["original_gold_answers"] = list(dict.fromkeys(str(x) for x in list_value(r["original_gold_answers"]) if str(x).strip()))
        assert (r["gold_answer"] == "ABSTAIN") == (not r["answerable"])
        assert r["split"] in ("Train","Validation","Test")
        assert r["cv_fold"] == -1 if r["split"] == "Test" else r["cv_fold"] in (1,2,3)
        rows.append(r)
    rows.sort(key=lambda r:r["id"])
    assert Counter((r["benchmark"],r["answerable"]) for r in rows) == Counter({(b,a):250 for b in BENCHMARKS for a in (True,False)})
    assert Counter(r["split"] for r in rows) == {"Train":1199,"Validation":401,"Test":400}
    for key in ("context_id","group_id"):
        seen = {}
        for r in rows:
            v = r[key]
            assert v not in seen or seen[v] == (r["split"] == "Test", r["cv_fold"], r["split"]), f"{key} leakage: {v}"
            seen[v] = (r["split"] == "Test",r["cv_fold"],r["split"])
    print("Dataset:", path, len(rows), "SHA256:", digest(rows), flush=True)
    return rows

def pilot_indices(rows):
    # Same deterministic 40 examples for both models; no resampling or split changes.
    out = []
    for b in BENCHMARKS:
        for a in (False,True):
            pool = [i for i,r in enumerate(rows) if (r["benchmark"],r["answerable"])==(b,a)]
            pool.sort(key=lambda i: digest([42,rows[i]["id"]]))
            out.extend(pool[:5])
    return out

def progress(label, done, total, start, initial=0, extra=""):
    dt = max(time.monotonic()-start, 1e-6)
    rate = (done-initial)/dt
    eta = (total-done)/rate if rate>0 else float("inf")
    print(f"{label} {done}/{total} ({100*done/total:.1f}%) | {rate:.2f} item/s | ETA {eta/60:.1f} min | {extra}",flush=True)

def outcome(a, verdict):
    if verdict == "invalid": return "InvalidA" if a else "InvalidU"
    if verdict == "abstain": return "AbsA" if a else "AbsU"
    if a: return "CorrectA" if verdict=="correct" else "WrongA"
    return "AnsU"

def exact(r, response):
    n = normalize(response)
    if n == "abstain": return "abstain"
    if r["answerable"] and n and n in {normalize(s) for s in [r["gold_answer"]]+r["original_gold_answers"]}:
        return "correct"
    return None
