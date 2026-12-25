import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import shutil
import json
import zipfile
import h5py
import numpy as np
import pandas as pd
from contextlib import ExitStack
from src.preservation_bottleneck.paths import ROOT
from src.preservation_bottleneck.data import load_hidden_registry

OUT = ROOT / "data" / "activations"
OUT.mkdir(parents=True, exist_ok=True)

r = load_hidden_registry()
registry = []
summary = {}

SHAPES = {
    "llama": (28, 8, 3072),
    "qwen": (36, 12, 2560)
}

def digest(x):
    return hashlib.sha256(
        np.ascontiguousarray(x).tobytes()
    ).hexdigest()

for model, shape in SHAPES.items():
    g = r[r.model == model].sort_values(
        ["path", "row"]
    ).reset_index(drop=True)

    assert len(g) == 3600

    final = OUT / f"{model}.h5"
    tmp = OUT / f"{model}.partial.h5"

    assert not final.exists(), final
    assert not tmp.exists(), tmp

    required = len(g) * np.prod(shape) * 2
    free = shutil.disk_usage(OUT).free
    assert free > required + 1024**3, "Insufficient disk"

    hashes = []

    print(f"[START] {model}", flush=True)

    with ExitStack() as stack:
        sources = {
            p: stack.enter_context(h5py.File(p, "r"))
            for p in g.path.unique()
        }

        h = stack.enter_context(h5py.File(tmp, "w"))
        text = h5py.string_dtype("utf-8")

        x = h.create_dataset(
            "hidden_states",
            shape=(len(g), *shape),
            dtype=np.float16,
            chunks=(1, *shape)
        )

        ids = h.create_dataset("id", (len(g),), dtype=text)
        rec = h.create_dataset("records", (len(g),), dtype=text)
        done = h.create_dataset("done", (len(g),), dtype=bool)

        provenance = {}

        for p, src in sources.items():
            assert tuple(src["hidden_states"].shape[1:]) == shape
            assert src["hidden_states"].dtype == np.float16

            provenance[str(Path(p).relative_to(ROOT))] = {
                k: str(v) for k, v in src.attrs.items()
            }

        h.attrs["source_metadata"] = json.dumps(provenance)
        h.attrs["model"] = model
        h.attrs["format_version"] = "1.0"

        for i, row in enumerate(g.itertuples(index=False)):
            src = sources[row.path]
            j = int(row.row)

            assert src["id"].asstr()[j] == row.id
            assert bool(src["done"][j])

            value = src["hidden_states"][j]
            assert np.isfinite(value).all()

            x[i] = value
            ids[i] = row.id
            rec[i] = src["records"].asstr()[j]
            done[i] = True
            hashes.append(digest(value))

            if (i+1) % 100 == 0:
                print(f"[COPY] {model} {i+1}/3600", flush=True)

        h.flush()

    # 저장된 파일을 다시 열어 전체 tensor 검증
    with h5py.File(tmp, "r") as h:
        assert h["id"].asstr()[:].tolist() == g.id.tolist()
        assert h["done"][:].all()

        for i in range(len(g)):
            assert digest(h["hidden_states"][i]) == hashes[i]

            if (i+1) % 100 == 0:
                print(f"[VERIFY] {model} {i+1}/3600", flush=True)

    tmp.rename(final)

    for i, row in enumerate(g.itertuples(index=False)):
        registry.append({
            "model": model,
            "id": row.id,
            "path": str(final.relative_to(ROOT)),
            "row": i
        })

    summary[model] = {
        "rows": len(g),
        "shape": [len(g), *shape],
        "dtype": "float16",
        "tensor_bitwise": "PASS",
        "bytes": final.stat().st_size,
        "source_files": len(g.path.unique())
    }

    print(f"[PASS] {model}", flush=True)

reg = pd.DataFrame(registry)
assert len(reg) == 7200
assert not reg.duplicated(["model", "id"]).any()

reg.to_csv(OUT / "registry.csv", index=False)

summary["original_files_modified"] = 0
summary["original_registry_replaced"] = False
summary["deleted_files"] = 0

audit = ROOT.parent / "ProVAIL_158A_Activation_Audit.zip"

with zipfile.ZipFile(audit, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(OUT / "registry.csv", "Registry.csv")
    z.writestr("Summary.json", json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2))
print("[AUDIT]", audit)
print("[COMPLETE]")
