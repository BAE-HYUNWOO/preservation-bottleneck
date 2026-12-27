"""Download the pinned research release."""

import argparse
import os
from pathlib import Path

REPO = "BAEHYUNWOO/preservation-bottleneck"

REVISIONS = {
    "model": "1304979809dcbd8b51d32544eda9d2e7ecfcb5fa",
    "dataset": "f6241351b0af48849144c1f0dac998387f92d0d0",
}

PATTERNS = {
    "model": ["artifacts/**"],
    "dataset": [
        "datasets/**",
        "detector/**",
        "evaluation/**",
        "oracle/**",
    ],
}


def download_release(destination):
    from huggingface_hub import snapshot_download

    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    for kind in ("model", "dataset"):
        print(f"[DOWNLOAD] {kind}", flush=True)
        snapshot_download(
            repo_id=REPO,
            repo_type=kind,
            revision=REVISIONS[kind],
            allow_patterns=PATTERNS[kind],
            local_dir=str(destination),
            token=os.environ.get("HF_TOKEN") or None,
            max_workers=2,
        )

    print(f"[COMPLETE] {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=os.environ.get("PB_DATA_ROOT", "research_data"),
    )
    args = parser.parse_args()
    download_release(args.output)


if __name__ == "__main__":
    main()
