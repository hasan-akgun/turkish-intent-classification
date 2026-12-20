# Final report: Turkish intent classification with OOD rejection

We ask when a small task-specific model is worth choosing over a frontier LLM for Turkish intent classification. The final comparison uses tracked experiment summaries. The team froze model checkpoints, prompts and thresholds before the final runs, and the runs used those frozen settings. See the test run history for the scope of each evaluation.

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
Regenerate the [full comparison](../results/final_test/final_comparison.md) from the repository root with `python -m src.benchmark.final_tables`. The command reads tracked summaries and writes the CSV and Markdown tables. The local OOD thresholds target 95% ID acceptance on validation, using MSP for the three baselines and energy for the Transformers.

| Model and mode | ID accuracy | ID Macro-F1 (60) | ID decision coverage | ID failure rate | OOD false acceptance (near / far) | AUROC | CPU batch-1 p50 ms | Checkpoint MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.8262 | 0.7889 | 94.55% | 0% | 43.9% (46.5% / 41.4%) | 0.921 | 0.55 | 21.8 |
| TextCNN | 0.7545 | 0.7175 | 95.19% | 0% | 68.7% (62.6% / 74.7%) | 0.840 | 0.40 | 1.4 |
| BiLSTM | 0.7512 | 0.7119 | 94.96% | 0% | 78.8% (76.8% / 80.8%) | 0.792 | 0.44 | 1.4 |
| DistilBERTurk | 0.8531 | 0.7702 | 94.55% | 0% | 43.9% (35.4% / 52.5%) | 0.901 | 17.7 | 273.3 |
| BERTurk | 0.8662 | 0.8242 | 95.06% | 0% | 34.3% (27.3% / 41.4%) | 0.918 | 32.5 | 443.4 |
| Codex gpt-6.3-astra, ID-only | 0.8954 | 0.8676 | 100% | 0% | n/a | n/a | unavailable | n/a |
| Codex gpt-6.3-astra, UNKNOWN-enabled | 0.8134 | 0.8300 | 90.55% | 7.53% | 0.0% (0.0% / 0.0%) | n/a | unavailable | n/a |

Local ID accuracy and Macro-F1 use predictions before rejection. Local decision coverage is the share of ID test rows accepted by the frozen threshold. CPU latency uses the common validation workload.

- In closed-set ID accuracy, Codex ID-only leads BERTurk by 2.9 percentage points and TF-IDF by 6.9 points. TF-IDF has higher Macro-F1 than DistilBERTurk. Batch-1 p50 is about 32 ms on CPU and 11.8 ms on the RTX 3050 Ti for BERTurk. TF-IDF's CPU p50 is about 0.55 ms. GPU batch results are in [the GPU benchmark directory](../results/llm_benchmark/gpu/).
- The ID-only LLM returned valid labels for all 2,974 rows. With UNKNOWN enabled, 57 ID rows were rejected and 224 went unanswered after the workspace ran out of credits. Both outcomes count as incorrect in the reported end-to-end ID metrics. The UNKNOWN-enabled run rejected all 198 OOD rows in its separate OOD package. The small, mostly LLM-drafted pool limits how far that rejection rate generalizes. [Decision metrics](../results/ood/llm_codex_v2_unknown_test.json)

Validation results, learning curves and per-class analysis: baselines in `results/baselines/` (curves, `per_class_f1.csv`, confusion matrices, `final_test/`), Transformers in `results/transformers/` (freeze manifest, final test results; the three-seed validation spread is Macro-F1 0.771 ± 0.009 for DistilBERTurk and 0.821 ± 0.003 for BERTurk). Test confusion matrices: `results/baselines/final_test/`, and `outputs/metrics/` for the Transformers (not committed).

## Test run history

- The team approved the frozen settings on December 19, 2026. Member 1 scored the three frozen baselines on all 2,974 closed-set ID rows and reported team-lead authorization in chat. Member 2 later recorded explicit authorization for one closed-set ID run per frozen Transformer checkpoint and scored both on the same 2,974 rows. [Team freeze](https://github.com/hasan-akgun/turkish-intent-classification/issues/9) · [Baseline run manifest](../results/baselines/final_test/run_manifest.json) · [Transformer test record](../results/transformers/final_test_results.json)
- The subsequent integration runs applied validation-selected thresholds to the local models on the ID and OOD test splits. They included another Transformer ID inference pass to export logits for energy scoring. That pass used the same frozen checkpoints and reproduced the published closed-set metrics. [Integration record](workstreams/04-llm-benchmark.md#final-test-run-2026-12-19-after-the-team-freeze)
- Member 4 used three LLM packages with the frozen v2 prompt. The ID-only ID package and the UNKNOWN-enabled OOD package completed. The UNKNOWN-enabled ID package retained the unanswered rows as errors after retries failed. The integration report attributes the LLM and OOD runs to the project lead's instruction. The [committed freeze manifest](../results/transformers/freeze_manifest.json) records the completed Member 2 runs and keeps additional final test execution on hold.

## Follow-up on the 224 unanswered ID cases

On December 20, 2026, the project lead authorized a separate retry of documented groups 55–59 from the UNKNOWN-enabled ID test. We reconstructed the five groups from the frozen split and seed 42 using the recorded row positions. The groups contained 50, 50, 50, 50, and 24 rows. The original request logs were unavailable, so the reconstruction could not be compared byte-for-byte with the earlier requests. The frozen v2 batch prompt matched the saved text. The retry requested `gpt-6.3-astra` at `xhigh` reasoning effort through Codex CLI `0.174.0-alpha.17` and sent only the reconstructed groups.

| Retry-only metric | Result |
|---|---:|
| Answered | 224 / 224 |
| Correct, with UNKNOWN counted as incorrect | 197 / 224 (87.95%) |
| Macro-F1 over 60 labels | 0.7244 |
| UNKNOWN decisions | 2 |
| ID decision coverage | 222 / 224 (99.11%) |
| Accuracy among accepted labels | 197 / 222 (88.74%) |
| Invalid answers or errors | 0 |

Codex reported 75,300 input tokens, including 12,544 cached input tokens, and 5,199 output tokens. Batch wall-clock times ranged from 23.3 to 32.4 seconds and include CLI startup. USD cost remains unavailable. The original full-split scores retain the 224 original errors. The retry metrics apply only to these five groups. [Retry summary](../results/llm_benchmark/runs/llm_codex_testfull_v2_unknown_retry_55_59/test_summary.json)

## LLM cost and resources
Codex reported 898,938 tokens for the ID-only test and 624,513 for the UNKNOWN-enabled test packages, for a total of 1,523,451 reported tokens. The UNKNOWN-enabled total comprises 590,397 tokens from the 55 ID groups with token reports and 34,116 from the OOD test. The records contain per-call token totals. The subscription run has no measured USD cost or per-call latency. [Run summaries](../results/llm_benchmark/runs/)

## Frontier LLM latency on the local validation workload

On December 20, 2026, we timed the same 500 MASSIVE validation utterances in the same seed-42 order as the local CPU benchmark. We requested `gpt-6.3-astra` at `xhigh` reasoning effort with the frozen zero-shot, ID-only v2 prompt. Codex CLI `0.174.0-alpha.17` made ten sequential requests of 50 utterances at concurrency 1. Each request used a fresh CLI process. There were no warm-up calls or retries.

| Metric | Result |
|---|---:|
| Valid responses | 500 / 500 |
| Batch latency p50 | 28.11 s |
| Batch latency p95 | 32.09 s |
| Total workload wall time | 290.70 s |
| Effective throughput | 1.72 valid responses/s |

Batch latency includes CLI startup, the subscription request and output writing. It excludes request construction and scoring. The p95 is descriptive across ten requests. The local CPU timings use warmed models at batch size 1 and time `adapter.predict()`. The two sets of timings describe distinct serving configurations. This validation run does not provide a batch-1 LLM latency or a measured speedup over the local models.

Codex reported 149,305 input tokens and 10,237 output tokens across the ten requests, with zero cached input tokens. USD cost remains unavailable. This benchmark used validation inputs only. The held-out comparison remains as published. [Benchmark record](../results/llm_benchmark/runs/frontier_codex_validation_500_bs50_c1/benchmark.json) · [Local CPU reference](../results/llm_benchmark/runs/bench_berturk_cpu4_a/benchmark.json)

### Matched batch-1 validation subset

We timed the first 16 utterances from the same seed-42 validation workload in the same order. All three measured models returned 16 valid labels at batch size 1 and concurrency 1. The Codex run requested `gpt-6.3-astra` with `xhigh` reasoning and the same ID-only v2 prompt. The local models used their frozen checkpoints and four CPU threads, with one untimed warm-up call on 20 separate validation examples.

| Model and serving configuration | p50 | p95 |
|---|---:|---:|
| Codex, fresh CLI process and remote request | 9.12 s | 11.73 s |
| DistilBERTurk, warmed local CPU | 25.62 ms | 32.09 ms |
| BERTurk, warmed local CPU | 46.63 ms | 64.09 ms |

Codex timing includes CLI startup, the network request and answer writing. Local timing includes text preprocessing, inference and result assembly. It excludes loading and warm-up. The small subset makes the p95 values descriptive. TF-IDF, TextCNN and BiLSTM remain in the 500-example CPU benchmark. Their frozen checkpoint files were unavailable on this workstation, so they have no matched-subset measurements. [Matched benchmark record](../results/llm_benchmark/runs/matched_validation_batch1_16/benchmark.json)

## When a task-specific model is worth choosing

For this 60-intent task, **BERTurk is a reasonable default when requests mostly fall within the supported intents, fast responses matter, and the application can tolerate the measured accuracy gap.** The frontier LLM is worth considering when individual mistakes are costly or unsupported requests are frequent.

- **Accuracy** — On the same 2,974 closed-set test rows, BERTurk reached **86.62%** accuracy and **82.42%** Macro-F1. ID-only Codex reached **89.54%** accuracy and **86.76%** Macro-F1. The accuracy gap of about 2.9 percentage points amounts to **87 additional errors** for BERTurk on this split. An application should weigh that gap against the consequences of an incorrect intent. [Final comparison](../results/final_test/final_comparison.md)
- **Latency** — On the same 16 validation utterances at batch size 1 and concurrency 1, BERTurk's median was **46.63 ms** on a warmed local CPU and Codex's was **9.12 s** through a fresh CLI process. The Codex measurement includes startup and network time. These figures describe response times for the tested serving setups. [Matched latency benchmark](../results/llm_benchmark/runs/matched_validation_batch1_16/benchmark.json)
- **Unsupported requests** — At its validation-selected rejection threshold, BERTurk accepted **68 of 198 OOD requests (34.3%)**. UNKNOWN-enabled Codex rejected **all 198** on this test set. Its original ID run also had **90.55% decision coverage**, with **224 unanswered cases** counted as errors. This small, mostly LLM-drafted OOD set supports the rejection result for these examples. Applications with frequent unsupported requests should weigh false acceptance alongside coverage and failures. [BERTurk OOD results](../results/ood/berturk_energy_test_final.json) · [Codex decision results](../results/ood/llm_codex_v2_unknown_test.json)

The experiments leave quality equivalence, frontier memory use, and dollar savings unverified.

## Limitations
1. The original UNKNOWN-enabled ID test retained all 224 credit-related errors in its denominator. The separate follow-up covers those documented groups only.
2. Single seed for the selected checkpoints; one LLM run per mode. The OOD set is small (198) and mostly LLM-drafted with model-assisted annotation, human review and adjudication of 15 disagreements; annotator 2 labels are not stored per row.
3. The full-split ID-only LLM result on validation used prompt v1; test is the first full-split ID-only run with v2 (v2 vs v1 on a 300-row validation subset: 0.8867 vs 0.8900).
4. Local benchmark conditions: Windows Balanced power plan, about 20% background CPU, CPU and GPU runs with different torch builds; the between-run spread was at most about 10% (`docs/workstreams/04-llm-benchmark.md`). Absolute latencies are indicative.
5. The official MASSIVE splits contain 129 distinct exact utterances shared between train and test. The 300-row LLM validation subset contained 12 exact train matches, all classified correctly.
6. The optional fallback, ONNX/INT8, distillation and calibration experiments beyond validation reliability plots remain open.
