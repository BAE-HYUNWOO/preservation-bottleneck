# The Preservation Bottleneck: Repair and Harm in Answerability-Guided Activation Steering

Research code and experimental artifacts for studying answerability detection, activation steering, and the trade-off between repairing incorrect responses and preserving correct ones.

## Experimental setting

Models: Qwen3-4B and Llama-3.2-3B-Instruct. Benchmarks: SQuAD 2.0, RepLiQA, Natural Questions and MuSiQue. The final balanced dataset contains 3,600 items. Each leave-one-dataset-out fold uses 1,200 training, 600 validation, 600 calibration, 300 IID test and 400 OOD test items. Use the final LODO manifest, not historical split labels. Earlier experimental exposure means these evaluations should not be described as untouched test sets.

## Environment

Recorded environment: Linux, Python 3.12.3, PyTorch 2.8.0+cu128. From the repository root:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The requirements record observed direct package versions, not a complete transitive lockfile. Installation in a fresh environment has not yet been validated. CPU replay does not require a GPU; generation requires compatible GPU hardware and local model weights. Historical scripts may require additional configuration and dependencies.

## Layout

- `src/preservation_bottleneck/`: canonical implementation
- `src/provail/`: compatibility namespace; other legacy modules retain historical names
- `notebooks/`: twelve ordered replay notebooks
- `config/`, `configs/`, `prompts/`: experimental settings and prompts
- `scripts/`, `tests/`: utilities and checks
- `data/`: local datasets, splits, activation registry and response banks
- `artifacts/frozen/`: frozen probes, predictors and directions
- `results/`: historical outputs still required by some replay and legacy routines

## Reproduction

Restore the required data, artifacts and result files at their original relative paths before running the notebooks. From the repository root run `python scripts/validate_final_data.py`, then execute notebooks 01–12 in order. Default execution is replay of existing experimental records. Legacy execution branches are not a validated end-to-end training pipeline. CPU replay was validated on the original AutoDL environment; fresh-install and GPU regeneration remain unverified.

## Release status

Code, data and frozen artifacts are intended for separate distribution. Download locations and redistribution permissions are pending verification. Do not upload raw benchmark data, credentials or intermediate caches indiscriminately. No license is granted by this README; licensing and citation metadata remain to be finalized before public release.
