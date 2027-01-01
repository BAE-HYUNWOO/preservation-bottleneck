"""Portable project and artifact paths."""
import os
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "PROVAIL_ROOT",
        str(Path(__file__).resolve().parents[2])
    )
).expanduser().resolve()

DATA = ROOT / "data"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
CONFIGS = ROOT / "configs"

MODEL_ROOT = Path(
    os.environ.get(
        "PROVAIL_MODEL_ROOT",
        "/root/rlads_models"
    )
).expanduser()

DATASET = DATA / "splits98" / "Dataset.parquet"
SPLIT_MANIFEST = DATA / "splits98" / "LODO_Split_Manifest.csv"
HIDDEN_REGISTRY = DATA / "activations" / "registry.csv"

def resolve_project_path(value):
    path = Path(value)

    if not path.is_absolute():
        return ROOT / path

    legacy = Path("/root/autodl-tmp/RLaDS")

    if path.is_relative_to(legacy):
        return ROOT / path.relative_to(legacy)

    return path
