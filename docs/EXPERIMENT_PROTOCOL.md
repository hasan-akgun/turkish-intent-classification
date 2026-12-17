# Shared experiment and integration contract

## Data and selection
Use UTF-8 CSVs from data/processed/{train,validation,test}.csv and the exact mapping in configs/label_to_id.json. Numeric class IDs must match mapping values, not an independently sorted label list. Never fit a vocabulary, tokenizer adaptation, classifier, teacher, calibration parameter, threshold or prompt example selection on test. Few-shot examples come only from train. Record duplicate analysis and preserve official splits. Primary selection metric: macro_f1_60 (fixed 60 classes); also report accuracy and macro_f1_present as emitted by the shared evaluator.

## Prediction files
Current required closed-set schema: sample_id,predicted_label. Exactly one row for each example in the selected split, no missing or duplicate IDs, label must be one of the 60 names. Extra columns are allowed. Example:

```csv
sample_id,predicted_label,confidence
validation_example,weather_query,0.82
```
The example ID is illustrative, not a real sample. The current evaluator rejects UNKNOWN and invalid labels and requires exact ID coverage.

```bash
python src/evaluation/evaluate.py --split validation --predictions outputs/predictions/<run-name>_validation.csv --model-name <run-name>
```

For OOD, rejection or invalid LLM responses, use separate evaluation logic; do not silently drop failed examples or coerce them to arbitrary valid labels. Report total attempted count, invalid/error count and accuracy with failures counted incorrect. Any valid-only score must be labeled with coverage and not presented as the full-split score. Agree on full-split Macro-F1 handling for invalid responses with Member 4 and document it before the final run (e.g. count invalid outputs as false negatives for their true class). Do not modify the existing strict evaluator silently.

## Proposed cross-workstream interface (coordinate before changing)
Local model owners expose a reusable load-and-predict interface accepting arbitrary UTF-8 texts with sample IDs, including unlabeled OOD samples. Return one record per input in the same order. A shared Python signature is not yet implemented; agree on adapters rather than forcing incompatible model internals into one trainer.

| Field | Meaning |
|---|---|
| sample_id | Stable unique string within split |
| predicted_label | Raw top-1 valid intent, before rejection; LLM may return UNKNOWN or invalid/null in separate records |
| confidence | Maximum softmax/probability for local classifiers, in [0,1]; null if unavailable |
| ood_score | Higher means more OOD-like; MSP score = 1 - confidence |
| accepted | Boolean after frozen threshold or LLM UNKNOWN decision; null if not evaluated |
| latency_ms | Measured duration, with timing scope documented |
| model_version | Exact model ID/revision or checkpoint identifier |
| status | ok / invalid / error; failed requests retained |

For combined rejection results, keep raw prediction and final decision separately (suggested final_label = predicted_label when accepted, UNKNOWN when rejected; failures retain status and are not successful UNKNOWN decisions). Optional logits: preserve numeric label_to_id ordering, sample IDs and model version; use only train logits for distillation. Never treat an LLM's self-reported confidence as a calibrated probability.

OOD dataset schema: sample_id,text,ood_type,source,group_id; ood_type is near or far. Keep independent annotation and adjudication records. Separate validation/test by paraphrase group.

## Reproducibility and artifacts
Use unique run names (model, configuration, seed). Record command, git commit, dataset/split, model/tokenizer revision, package versions, seed, hyperparameters, device, thread count, batch size, precision, checkpoint path and size, training time, parameter count, and metrics. Record truncation when relevant. Keep history.csv and summary.json (or equivalent) plus predictions. Current neural outputs: outputs/neural/<run-name>/best.pt, history.csv, summary.json; outputs/predictions/<run-name>_<split>.csv; outputs/metrics/<run-name>/. outputs/ is ignored. Share large checkpoints in an agreed external team store, with access instructions and preferably hashes. Commit compact summaries, plots and reproducibility manifests to results/<workstream>/ as appropriate; avoid secrets or large raw outputs. Do not invent values for missing measurements.

## OOD metrics
Use validation ID and OOD for threshold selection; specify the target in advance (e.g. ID acceptance target). For MSP, accept if confidence >= threshold (equivalently 1-confidence <= 1-threshold). Report ID false rejection, OOD false acceptance, coverage, accepted accuracy, AUROC and AUPR with OOD positive where continuous scores exist. Report near/far separately. For LLMs without continuous scores, compare decision rates only. Explicitly document score orientation and denominators. Separate invalid/error responses from legitimate UNKNOWN decisions.

## Benchmark
Use same hardware and workload for local comparisons; log CPU/GPU, threads, precision, batch and input length. Warm up, use eval/inference mode, synchronize GPU timings. CPU batch 1 latency; GPU batch 1 and feasible larger batches (8/16/32) separately. Report p50/p95 (p99 when feasible), throughput, checkpoint size and RAM/VRAM when measurable. Distinguish tokenization-inclusive latency from inference-only latency, cold start, and throughput. API timings include network/retry overhead and are not directly equivalent to local inference. Record actual token counts, dated pricing, costs and error/retry policy. No paid calls without budget approval.

## Freeze and handoff
Before final ID/OOD tests, agree on model checkpoints, seeds, prompts, thresholds, error policy and benchmark settings; record them in a manifest. Do not retune on test. Run shared evaluator and OOD evaluator as applicable; save commands and actual output. Report class-level confusion, learning curves, quality/latency trade-offs and limitations. Another member must be able to reproduce reported figures. Keep missing metrics explicitly unavailable.

## Git
From a clean working tree: git fetch origin, git switch <assigned-branch>, git merge origin/main. Resolve conflicts deliberately; never overwrite other work. Use small commits, push assigned branch, open PR for review. Shared contract changes require coordination. API keys belong in environment variables, not source or logs.
