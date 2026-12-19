# Final closed-set ID test

Run `baselines_final_20261219T165806Z` evaluated the three validation-selected seed-42 checkpoints on all 2,974 rows of the official MASSIVE tr-TR test split. All checkpoint hashes and the label mapping matched the [combined team freeze](https://github.com/hasan-akgun/turkish-intent-classification/blob/938718b2b321aae65d48e6a91bd471c43e9fed62/results/transformers/freeze_manifest.json). Member 1 reported explicit authorization from the team lead in chat on 2026-12-19. The referenced main-branch manifest still recorded the execution hold at the time of the run.

| Model | Validation Macro-F1 (60) | Test Macro-F1 (60) | Test accuracy | Correct / 2,974 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 79.65% | 78.89% | 82.62% | 2,457 |
| TextCNN | 71.99% | 71.75% | 75.45% | 2,244 |
| BiLSTM | 71.23% | 71.19% | 75.12% | 2,234 |

![Final test comparison](test_comparison.png)

The test split represents 59 classes. `cooking_query` has zero support. Macro-F1 over all 60 classes includes its zero score. The highest test accuracy and Macro-F1 belong to the already selected character TF-IDF model. The selected neural models retain their validation-selected settings and weights.

## Reports and reproduction

- [Full-precision metrics](summary.csv) and [per-class precision, recall and F1](per_class.csv)
- Confusion matrices (actual intent on rows, predicted intent on columns) for [TF-IDF](tfidf_confusion_matrix.csv), [TextCNN](textcnn_confusion_matrix.csv) and [BiLSTM](bilstm_confusion_matrix.csv)
- [Run manifest](run_manifest.json) with exact commands, input and checkpoint hashes, device, package versions and output paths.

All 8,922 predictions passed sample ID, valid-label, model-version and score checks. The shared evaluator produced metrics, class reports and confusion matrices for each model. Each matrix sum was 2,974 and recalculated metrics matched the saved reports. CPU batch size 64 with four OpenMP and OpenBLAS threads was used for this evaluation. These are quality results. Member 4's separate benchmark provides latency and memory measurements. Raw confidence and MSP scores remain available for Member 3's frozen rejection rule.

## Handoff

The separate archive `baseline_final_test_seed42.zip` contains 19 files (292,403 bytes). Its SHA-256 is `f9b44f01772b843f1aaf3456fd26a029eb603a176f77757a1cb6f70a354326a0`. It contains the three raw test prediction CSVs, evaluator reports, exact inference and evaluation commands, summary tables and the comparison figure. Every archive member was checked against its local original. Model checkpoints remain available through the previously shared `baselines_seed42.zip`.

Members 3 and 4 can extract the final-test archive at the repository root and use the paths listed in the run manifest. Each prediction CSV preserves `sample_id`, raw `predicted_label`, `confidence`, `ood_score`, `model_version` and `status`.
