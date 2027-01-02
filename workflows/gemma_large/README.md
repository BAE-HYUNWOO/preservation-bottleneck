# Preservation Bottleneck: unified-protocol rerun in progress

The active release is intentionally incomplete. Llama-3.2-3B and Gemma-3-12B-it intervention results, detector/steering predictors and affected historical supplementary records have been retired from main pending a unified rerun. Direct QA and five external baselines remain (36,000 records per pending model). Qwen3-4B and Qwen3-8B retain all 114,000 original normalized evaluation rows each. Cross-model statistical results are pending recalculation. Missing records are not zero-valued results.

The original full release is preserved in the pre-reset archive branch and in the original checksum-verified transfer ZIP backups held by the owner. All original experiment workflow source code is retained. Source-only initial screening records for the pending models remain as reusable acquisition evidence; they are not frozen final policies.

See `Protocol_Status.json` for machine-readable status. Do not use this interim release as a finished four-model comparison. This does not erase repository history.

---

## Previous documentation (historical)

Gemma-3-12B-it workflow source selected by dependency closure. File names and import references have been renamed descriptively. Original input/output paths remain unchanged as historical compatibility contracts. This workflow requires a separate legacy-compatible project layout and its original dependencies; the GPU workflow has not been run end-to-end after renaming. Use the repository CPU verification script with normalized release data.

## Current Gemma protocol rerun
The official Gemma adaptive run uses the original-grid fixed strength as the reference in every fold. RepLiQA and NQ were refitted; the other folds and all other models are unchanged. Use `src.gemma12b_protocol_rerun all` followed by the stages in `src.gemma12b_protocol_followup` in the original AutoDL project layout. Legacy stages are retained as prerequisite source, not the current adaptive evaluation. The normalized evaluation and numerical audit are distributed through the dataset repository and the updated transfer archive. Rerun-specific analytical token costs are recomputed from the actual rerun generations with the original retokenization convention; derived gate replays have no imputed cost.
