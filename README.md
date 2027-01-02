# Preservation Bottleneck: unified-protocol rerun in progress

The active release is intentionally incomplete. Llama-3.2-3B and Gemma-3-12B-it intervention results, detector/steering predictors and affected historical supplementary records have been retired from main pending a unified rerun. Direct QA and five external baselines remain (36,000 records per pending model). Qwen3-4B and Qwen3-8B retain all 114,000 original normalized evaluation rows each. Cross-model statistical results are pending recalculation. Missing records are not zero-valued results.

The original full release is preserved in the pre-reset archive branch and in the original checksum-verified transfer ZIP backups held by the owner. All original experiment workflow source code is retained. Source-only initial screening records for the pending models remain as reusable acquisition evidence; they are not frozen final policies.

See `Protocol_Status.json` for machine-readable status. Do not use this interim release as a finished four-model comparison. This does not erase repository history.

---

## Previous documentation (historical)

# The Preservation Bottleneck

Research artifacts for answerability-guided activation steering: detecting unanswerability, repairing incorrect responses, and preserving correct responses.

## Scope
This release candidate covers Llama-3.2-3B-Instruct, Qwen3-4B, Qwen3-8B and Gemma-3-12B-it. The core benchmark data comprises 3,600 items from SQuAD 2.0, RepLiQA, Natural Questions and MuSiQue. External transfer adds 800 items from NewsQA and Qasper. The original experiment history includes previous experimental exposure, so the evaluation sets should not be described as untouched test sets.

The primary CPU replay uses recorded judgments, not new model outputs. Each model has 19 policy/baseline variants and 114,000 fold-item-method rows (456,000 across four models). Gemma includes 96,000 recorded rows and 18,000 deterministic A-only gating replays assembled from recorded outcomes, not new inference. For each method, IID has 1,200 rows; OOD has 4,800 rows (1,600 core entries and 3,200 external entries weighted 0.25). OOD effective N is 2,400. Repeated folds are not independent questions.

## Reproduce recorded metrics

Download the corresponding dataset repository to a local directory, then:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/verify_results.py --dataset-dir /path/to/dataset
```

Use `--model qwen3_8b` (or `qwen3_4b`, `llama_3_2_3b`, `gemma3_12b_it`) to verify one model. Use `--output metrics.json` to write an optional integrity report; this is not a publication table. The check verifies weighted accuracy, A-Acc, U-Acc, decision macro-F1, repair, harm, baseline pairing and coverage.

## Layout
- `scripts/`: standalone CPU verification of the normalized dataset.
- `checks/`: audited reference metrics used as integrity checks.
- `workflows/compact_models/`: selected original Llama/Qwen 4B experiment implementations and required helper modules.
- `workflows/qwen_large/`: selected Qwen 8B experiment implementations and required helper modules.
- `workflows/gemma_large/`: selected Gemma-3-12B-it experiment implementations and required helper modules.
- `requirements-recorded.txt`: versions recorded in the original project, not a tested transitive environment lock.

The workflow files have descriptive names. Historical input/output directory conventions remain inside the workflow code to preserve the original experimental logic. The three workflow trees are separated because model-specific implementations and external baseline engines differ. They require the original compatible project layout, local base model weights, benchmark inputs, activations and configuration; this is not a validated fresh-install GPU reproduction pipeline. CPU replay was independently validated on the original AutoDL hosts. No fresh GPU inference or new judging was performed.

## Data and artifacts
The dataset candidate contains normalized outcomes and screened supplementary numerical records; the model candidate contains frozen detector/adaptive artifacts and direction vectors, not foundation-model weights. Raw questions, contexts, gold answers, generated free text, credentials and judge caches are not included in the new numerical candidate. Some benchmark metadata and fields may require additional review. The separate raw benchmark data distribution is not covered by this candidate.

Missing Qwen3-8B policy FLOPs and the three derived Gemma A-only policies' FLOPs are not zero and are not imputed. In Gemma, recorded Detector+Fixed/Adaptive/Adaptive+P apply to flagged predicted-unanswerable items and map to the corresponding _U methods. Supplementary source tables may retain historical outcome conventions; use normalized evaluation records for main accuracy/F1 calculations.

## Release status
This is a private release candidate. Licensing, data redistribution, author/citation details and final public repository publication must be reviewed before upload. Do not link an author-identifying repository as an anonymous supplementary artifact.


## Gemma protocol update
See [current Gemma rerun workflow](workflows/gemma_large/README.md). The refreshed Gemma evaluation uses the same fixed-grid reference rule in all four folds. The three other models are unchanged. The CPU check expects the refreshed Gemma dataset; rerun-specific analytical token costs are recomputed using the original convention.
