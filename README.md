# The Preservation Bottleneck

Repair and harm in answerability-guided activation steering.

## Experimental setting

Qwen3-4B and Llama-3.2-3B-Instruct are evaluated using four frozen leave-one-dataset-out (LODO) configurations over SQuAD 2.0, RepLiQA, Natural Questions and MuSiQue. Each fold has 1,200 training, 600 validation, 600 calibration, 300 IID test, and 400 OOD test items. Two additional external benchmarks, NewsQA and QASPER, have 400 balanced items each (200 answerable and 200 unanswerable), evaluated under all four frozen configurations. Each repeated external item–fold record receives weight 0.25. The integrated OOD evaluation therefore has 2,400 effective items per model and method.

## Quick start

Obtain the accompanying artifact bundle and set its local path:
```sh
python -m pip install -e ".[notebook]"
export PB_DATA_ROOT=/absolute/path/to/artifact_bundle
python -m preservation_bottleneck.replay
```

Three notebooks are provided for inspecting the dataset and detector, reproducing the main evaluation, and reproducing the oracle and uncertainty analysis. The Python replay uses adjudicated outcomes and recorded FLOPs, not a new GPU inference or judge run. For optional inspection of trusted frozen probes and directions, install `.[frozen]`; use the original package versions recorded in the experimental environment if loading pickled estimators. Do not load joblib files from untrusted sources.

## Files

- `src/preservation_bottleneck/`: scoring, frozen detector and steering primitives, semantic judgment utilities, GPU generation primitives, oracle and statistical replay.
- `notebooks/`: three focused analysis notebooks.
- `configs/`, `prompts/`: model architecture and baseline prompt specifications.
- `results/`: recorded reference tables and core-only supplementary diagnostics.
- Artifact bundle: item outcomes, cost provenance, oracle evidence, split identifiers, frozen parameters, and detector evaluation.

## Metric definitions

Accuracy is the weighted rate of CorrectA and AbsU. Decision macro-F1 is computed from the weighted confusion matrix; CorrectA, WrongA and AnsU count as answering, whereas invalid outcomes do not. rFLOPs is the arithmetic mean of ratios of weighted method FLOPs to direct QA FLOPs within each frozen fold, not a pooled ratio. The cost records include estimates, not hardware counter measurements.

External oracle expansion uses the matched oracle plus the available additional screened actions; it is not a claim of exhaustively running every screened action on every external item. Combined expanded results also use recorded core aggregate oracle counts (Qwen 1341; Llama 1284); item-level core expanded parity is not claimed. Core-only supplementary diagnostics are kept separate from the six-benchmark integrated main table. The external HDR confidence intervals use 50,000 item-clustered, answerability-stratified bootstrap replicates, with four folds per item and Holm correction for primary Adaptive comparisons.

## Scope and release status

This bundle reproduces the final recorded main and oracle tables from item-level evidence. It does not claim a portable end-to-end fresh-training or GPU regeneration pipeline. Historical experiment implementation and full activation caches are retained privately on the original research machine. Earlier experimental exposure means these evaluations should not be described as untouched test sets. Dataset text redistribution, publication visibility, license and citation metadata must be reviewed before public release. No benchmark text or generated response text is included in the default artifact bundle.

The generation primitives retain prompt validation, greedy decoding, and full/prefix-cached residual injection. They require compatible CUDA PyTorch and Transformers; GPU parity has not been rerun for this refactored package. Use the recorded environment and supply original prompt-template settings (including Llama date where applicable).

<!-- RELEASE-REPRODUCTION-START -->
## Downloading the research release

- [Model artifacts](https://huggingface.co/BAEHYUNWOO/preservation-bottleneck)
- [Dataset and evaluation records](https://huggingface.co/datasets/BAEHYUNWOO/preservation-bottleneck)

Both repositories currently require authorized access.

### Installation and CPU reproduction

```bash
pip install -e .
hf auth login

python -m preservation_bottleneck.download --output research_data

export PB_DATA_ROOT="$PWD/research_data"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python tests/test_replay.py
```

The downloader combines model artifacts and evaluation
records using pinned Hugging Face revisions.

### Reproduction notebooks

| Notebook | Purpose |
|---|---|
| datasets_and_detector.ipynb | Dataset and detector analysis |
| main_evaluation.ipynb | Main evaluation |
| oracle_and_statistics.ipynb | Oracle and statistical analysis |

### Validation status

- CPU replay reported agreement with all ten reference tables.
- All 16 frozen Joblib artifacts loaded successfully.
- All 12 NPZ artifacts loaded successfully.
- All three reproduction notebooks executed successfully.
- Fresh-environment installation remains to be validated.
- Remote Hugging Face download remains to be validated.
- End-to-end GPU regeneration has not been verified.

The release supports reproduction from recorded experimental
outputs rather than verified end-to-end model training.

Only load serialized artifacts from trusted sources.
<!-- RELEASE-REPRODUCTION-END -->
