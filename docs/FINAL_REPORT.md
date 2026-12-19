# Final report: Turkish intent classification with OOD rejection

All numbers below come from files in this repository; the source is named next to each table. Test numbers were produced once per model after the team freeze (issue #9) and nothing was tuned on test.

## Task and data
Amazon MASSIVE tr-TR, 60 intents: train 11,514, validation 2,033, test 2,974 (59 classes present in test, `cooking_query` has no support; Macro-F1 (60) counts it as 0). OOD sets built by Member 3: validation 196 and test 198 rows, each half near and half far OOD (`data/ood/`, `docs/ood/annotation_policy.md`). Selection metric: Macro-F1 over 60 classes. Thresholds and prompts were chosen on validation only.

## Models
| Model | Owner | Frozen checkpoint |
|---|---|---|
| TF-IDF (char_wb 3-5) + LogReg, C=5 | Member 1 | `tfidf_charwb35_c5_seed42` |
| TextCNN, lr 0.002 | Member 1 | `textcnn_lr002_seed42` |
| BiLSTM, lr 0.002 | Member 1 | `bilstm_lr002_seed42` |
| DistilBERTurk, lr 3e-5, bs 16, 3 epochs | Member 2 | `distilberturk_sweep_lr3e5_bs16_seed42` |
| BERTurk, same settings | Member 2 | `berturk_sweep_lr3e5_bs16_seed42` |
| Codex `gpt-6.3-astra` (reasoning xhigh), zero-shot prompt v2 | Member 4 | no training; chat-style runs on the Codex subscription |

## Results on the test split
Source: `results/final_test/final_comparison.md` (built by `src/benchmark/final_tables.py`). OOD operating point: 95% of ID validation accepted, one threshold per model chosen on validation (MSP for the three baselines, energy for the Transformers).

| Model | ID acc | ID Macro-F1 (60) | OOD false accept. | near / far | AUROC | CPU b1 p50 ms | Checkpoint MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.8262 | 0.7889 | 43.9% | 46.5 / 41.4 | 0.921 | 0.55 | 21.8 |
| TextCNN | 0.7545 | 0.7175 | 68.7% | 62.6 / 74.7 | 0.840 | 0.40 | 1.4 |
| BiLSTM | 0.7512 | 0.7119 | 78.8% | 76.8 / 80.8 | 0.792 | 0.44 | 1.4 |
| DistilBERTurk | 0.8531 | 0.7702 | 43.9% | 35.4 / 52.5 | 0.901 | 17.7 | 273.3 |
| BERTurk | 0.8662 | 0.8242 | 34.3% | 27.3 / 41.4 | 0.918 | 32.5 | 443.4 |
| Codex gpt-6.3-astra | 0.8954 | 0.8676 | 0.0% | 0 / 0 | n/a | unavailable | n/a |

Reading:
- Quality ranking on ID test: Codex > BERTurk > DistilBERTurk > TF-IDF > TextCNN ≈ BiLSTM by accuracy. By Macro-F1 (60) TF-IDF (0.789) is above DistilBERTurk (0.770), as already seen on validation.
- BERTurk is 2.9 accuracy points behind Codex on ID, but it runs locally in about 32 ms (CPU, batch 1) and 11.8 ms (RTX 3050 Ti, batch 1); TF-IDF costs about 0.55 ms and loses 6.9 accuracy points to Codex. GPU batch 8/16/32 numbers: `results/llm_benchmark/gpu/`.
- OOD: the LLM rejected 198/198 OOD test rows. That is not a fair comparison with the thresholded local models: the OOD pool is small, mostly LLM-drafted, and the LLM numbers also depend on the UNKNOWN prompt (see limitations). Local detectors let 34-79% of OOD through at 95% ID acceptance.
- Closed-set LLM row: ID-only run, 2974 of 2974 answered, 0 invalid. LLM OOD-decision details: ID false rejection 1.92%, coverage 90.55%, ID failure rate 7.53% (see limitation 1); `results/ood/llm_codex_v2_unknown_test.json`.

Validation results, learning curves and per-class analysis: baselines in `results/baselines/` (curves, `per_class_f1.csv`, confusion matrices, `final_test/`), Transformers in `results/transformers/` (freeze manifest, final test results; the three-seed validation spread is Macro-F1 0.771 ± 0.009 for DistilBERTurk and 0.821 ± 0.003 for BERTurk). Test confusion matrices: `results/baselines/final_test/`, and `outputs/metrics/` for the Transformers (not committed).

## LLM cost and resources
Measured Codex-reported tokens: 898,938 (ID-only test) + 590,397 (UNKNOWN-enabled ID test, 55 of 60 calls) + 34,116 (OOD test) = 1,523,451 tokens (per-call totals; input/output not split). The runs used the Codex subscription workspace, so there is no per-token USD price and no cost in USD is reported. Latency was not recorded per call (four calls ran in parallel). Run-level files: `results/llm_benchmark/runs/llm_codex_*test*`.

## Limitations
1. The UNKNOWN-enabled ID test run is incomplete: the last 224 rows (groups 55-59) got no answer because the Codex workspace ran out of credits (first attempt and two reruns all failed). They are scored as errors under the agreed policy, which is why that run's end-to-end accuracy is 0.8134 and its failure rate 7.5%. Rerun those five groups to complete it. The ID-only run (headline LLM number) is complete.
2. Single seed for the selected checkpoints; one LLM run per mode. The OOD set is small (198) and mostly LLM-drafted with model-assisted annotation, human review and adjudication of 15 disagreements; annotator 2 labels are not stored per row.
3. The full-split ID-only LLM result on validation used prompt v1; test is the first full-split ID-only run with v2 (v2 vs v1 on a 300-row validation subset: 0.8867 vs 0.8900).
4. Local benchmark conditions: Windows Balanced power plan, about 20% background CPU, CPU and GPU runs with different torch builds; the between-run spread was at most about 10% (`docs/workstreams/04-llm-benchmark.md`). Absolute latencies are indicative.
5. Cross-split repeated utterances exist in MASSIVE (analysis in `src/data/` reports); the official splits were not changed, and the 300-row validation subset had 12 exact train matches (all correct).
6. The test split was used once for each model. The main manifest still records `final_test_authorized: false`, while Members 1 and 2 ran test and the LLM and OOD test runs were done on the project lead's instruction; the authorization trail is therefore informal and should be stated when the report is submitted.
7. Not done (additional targets): offline LLM fallback, ONNX/INT8, distillation, calibration beyond validation reliability plots.
