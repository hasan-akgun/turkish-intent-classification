# Member 4 — Frontier LLM and performance benchmark

Branch: feature/llm-benchmark. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Tasks
- [~] Select at least one accessible frontier LLM; record exact model ID/version, date, access and approved API budget. Store keys in environment variables; do a small validation pilot before paid full runs. (Decision 2026-12-19: no paid API. LLM runs are blind chat/subagent runs on a subscription model; see "Manual chat-based LLM run". Pilots done on claude-sonnet-5-5 (subagent, self-reported) and Codex gpt-6.3-astra (config value); the model for the final run is still to be frozen.)
- [x] Version prompts with all 60 label names and short descriptions. Zero-shot has no examples; few-shot uses a fixed set from train only. Separate ID-only and UNKNOWN-enabled prompts. (src/llm/prompts.py, now v2 with Member 3's description review applied; v1 runs below used v1 and their exact prompt text is stored in each run's summary.)
- [~] Evaluator and scorer implemented. evaluate_llm.py (API path) was smoke-tested with a mock provider only; manual_eval.py scored one real blind run (below). Automatic evaluation with structured intent response, raw response, parsed label, sample_id, tokens, latency and retry/error records. Keep every attempted example; apply the agreed invalid-response policy. No manual correction or silent dropping.
- [x] Local benchmark skeleton and adapters (src/benchmark/{benchmark_models,adapters}.py) run end to end on all five real checkpoints, CPU and GPU (2026-12-19). Separate loading, warm-up and inference; CPU batch 1 at fixed threads, GPU batch 1 and larger batches. Settings are still proposals pending team approval.
- [~] p50/p95 latency, throughput, RSS/VRAM, checkpoint size, hardware and timing scope are recorded for the five local models (see "Local benchmark results"). LLM latency, tokens and cost are not measurable (manual chat run) and stay marked unavailable. Not final: settings not yet frozen by the team.
- [x] Aggregation script runs (ID quality + CPU/GPU latency tables and quality-vs-latency plot in results/llm_benchmark/); OOD input pending Member 3. Aggregate ID metrics from Members 1/2, OOD decisions from Member 3, and LLM results. Produce quality/latency/resource comparison and plots. Freeze prompts and settings before final test. Final test comparison: results/final_test/final_comparison.{csv,md} (src/benchmark/final_tables.py).

## Proposed files
src/llm/prompts.py, src/llm/evaluate_llm.py, src/benchmark/benchmark_models.py, src/benchmark/compare_results.py. Coordinate class descriptions and UNKNOWN/error policy with Member 3. Do not change ID evaluator to accept invalid labels without team agreement.

## Handoff and acceptance
Request checkpoint access, model loading instructions, parameter counts, predictions and settings from Members 1/2. Request OOD schema and thresholds from Member 3. Share pilot outputs early. Done when versioned prompts and API evaluator run, raw responses/predictions/token and error records are complete, local CPU benchmark is measured (GPU separate if available), and reproducible ID/OOD quality/resource tables and charts exist. If API budget limits coverage, disclose exact subset and do not compare it as if it were the full test.

## Additional target
After core experiments, evaluate offline LLM fallback using cached predictions: route low-confidence inputs to LLM, permit UNKNOWN, compare quality, OOD false acceptance, routing rate, cost and serial latency against always-LLM. Use validation-selected thresholds only.

## Status (2026-12-19)
Code on this branch: src/llm/{prompts,evaluate_llm,manual_eval}.py, src/benchmark/{benchmark_models,adapters,compare_results}.py, tests/test_llm_eval.py, requirements-benchmark.txt. Run tests with `python -m unittest tests/test_llm_eval.py`.

### Manual chat-based LLM run
`python -m src.llm.manual_eval package ...` builds a zip (instructions, utterances without gold labels, PROGRESS.md); `python -m src.llm.manual_eval score ...` scores pasted answers into outputs/llm/<run>/ using the same invalid-response policy as evaluate_llm.py. Tokens, latency and cost are not measurable and are reported as unavailable. Only the seeded subset is evaluated and must be reported as a subset.

First real result (validation only, 300-row seeded subset, zero-shot ID-only, prompt v1-batch, one blind subagent run, model self-reported as claude-sonnet-5-5): accuracy 0.8667, macro_f1_60 0.7320, coverage 1.0. Twelve of the 300 rows have an exact text match in train (all correct); the other 288 give 0.8611. A single run; no seed or repeat variance is known.

### Same-subset comparison (validation, the 300 LLM rows)
Command: `python -m src.benchmark.compare_results --split validation --paired-llm-run llm_subagent_sonnet55_val300_zeroshot --pair <model>=bench_<name>_cpu4_a ... --out results/llm_benchmark` (full table: results/llm_benchmark/paired_subset_validation.csv). Local rows use Member 1's baselines_seed42.zip (SHA-256 3af9171a...dea matches checkpoint_manifest.json) and Member 2's transformer-freeze-2026-12-18-v2.zip (SHA-256 bd59c283...ac matches freeze_manifest.json handoff_bundle; all 25 file hashes in the manifest matched). The shared evaluator reproduced all five full-validation results (below).

| Model | Accuracy, 300 rows | Macro-F1 (60), 300 rows | Accuracy, 288 non-duplicate rows | Full validation acc / Macro-F1 (60) |
|---|---:|---:|---:|---:|
| Codex (gpt-6.3-astra, zero-shot) | 0.8900 | 0.7647 | 0.8854 | 0.8942 / 0.8657 |
| Codex (gpt-6.3-astra, few-shot) | 0.8833 | 0.7762 | 0.8785 | not run |
| LLM (claude-sonnet-5-5 subagent, zero-shot) | 0.8667 | 0.7320 | 0.8611 | not run |
| BERTurk | 0.8367 | 0.7286 | 0.8299 | 0.8647 / 0.8248 |
| DistilBERTurk | 0.8233 | 0.6664 | 0.8194 | 0.8475 / 0.7792 |
| TF-IDF (charwb35 C5) | 0.7967 | 0.6539 | 0.7882 | 0.8278 / 0.7965 |
| BiLSTM (lr 0.002) | 0.7333 | 0.6008 | 0.7257 | 0.7634 / 0.7123 |
| TextCNN (lr 0.002) | 0.7267 | 0.6169 | 0.7153 | 0.7536 / 0.7199 |

Single seed, single LLM run, validation only. Macro-F1 over 60 classes on 300 rows is noisy (few examples per class); read accuracy first. The LLM is only compared on the 300-row subset; on the full validation split TF-IDF has a higher Macro-F1 than DistilBERTurk, which the subset ordering does not show.

### Second LLM run: Codex (same 300 rows)
Same package (`manual_eval package --split validation --n 300 --name codex_val300`, identical sample IDs), zero-shot ID-only, prompt v1-batch, scored with `manual_eval score --run-name llm_codex_val300_zeroshot --run-date 2026-12-19`. Run through the user's own Codex CLI subscription (`codex-cli 0.166.0`, model `gpt-6.3-astra` and reasoning `xhigh` as read from config.toml, not self-verified), no paid API. `codex exec --sandbox read-only --ephemeral` in an empty directory, 6 groups of 50 rows passed in the prompt (no file or label access); answers concatenated unchanged. Result: 300 attempted, 300 ok, 0 invalid; accuracy 0.8900, Macro-F1 (60) 0.7647, 288 non-duplicate rows accuracy 0.8854 (paired table: results/llm_benchmark/codex_paired/paired_subset_validation.csv). The two LLMs gave the same label on 92% of the 300 rows. Single run per model, one seed, 300 rows: the 2.3-point accuracy gap to the Claude run is within noise range and must not be presented as a ranking. Latency, tokens and cost are not measurable. Answers are in outputs/ (not committed).

### Codex full validation and few-shot (added 2026-12-19)
Same method as above (codex exec, read-only sandbox, empty directory, 50 rows per call, answers concatenated unchanged). Zero-shot on the full validation split (package codex_valfull, 2033 rows, 41 calls): 2033 ok, 0 invalid, accuracy 0.8942, Macro-F1 (60) 0.8657. This is the only LLM number on the full split, so it is directly comparable with the local full-validation results (BERTurk 0.8647 / 0.8248, TF-IDF 0.8278 / 0.7965): Codex is ahead of BERTurk by 2.95 points accuracy (89.42% vs 86.47%) and 4.1 points Macro-F1 on one run, one seed. Few-shot (fixed examples from train only, prompt in package codex_val300_fewshot) on the 300-row subset: 300 ok, 0 invalid, accuracy 0.8833, Macro-F1 0.7762, versus zero-shot 0.8900 / 0.7647 on the same rows: no clear few-shot gain; the differences are within noise for 300 rows. Prompts are still v1-batch and unfrozen. Summaries: results/llm_benchmark/runs/llm_codex_valfull_zeroshot and llm_codex_val300_fewshot; paired table: results/llm_benchmark/codex_fewshot_paired/. comparison_validation.* now also lists these LLM runs (the full run is labelled "full split" in the scope column). Latency, tokens and cost not measurable. Duplicate sensitivity on the full split was not computed.

### Prompt v2 and UNKNOWN-enabled run (added 2026-12-19)
Prompt v2 = v1 plus 13 label description changes and the UNKNOWN wording from Member 3's docs/ood/label_description_review.md (calendar_set, email_query, email_sendemail, email_querycontact, email_addcontact, iot_hue_lightchange, iot_wemo_on/off, music_likeness, recommendation_locations, social_post, transport_query, general_quirky). `manual_eval` gained `--allow-unknown` and `--input-csv` (unlabeled OOD rows). Same Codex method as above (gpt-6.3-astra from config, read-only sandbox, 50 rows per call, answers unchanged, blind: only `sample_id,text` were sent, no `ood_type`). Member 3's reviewed `data/ood/validation.csv` was read from origin/feature/ood-detection (196 rows, 98 near + 98 far, 190 `llm_assisted`, 6 manual); the test split was not touched. Scored with Member 3's `src/ood/evaluate_ood.py` (not copied into this branch); decision rates only, no AUROC for LLM decisions.

| Rows | Result (UNKNOWN-enabled v2, zero-shot) |
|---|---|
| OOD validation, 196 | 196 ok, 0 invalid; UNKNOWN on 196/196 (near 98/98, far 98/98); OOD false acceptance 0.0% |
| ID validation, 2033 | 2033 ok, 0 invalid; UNKNOWN on 40 (ID false rejection 1.97%, coverage 98.03%); accepted accuracy 0.8926; end-to-end accuracy 0.8751; Macro-F1 (60, UNKNOWN counted wrong) 0.8535 |

Reading: the proposed 95% ID acceptance target is met (98.0% coverage) with 0% OOD false acceptance on this set. The 40 ID rejections are mostly very short or context-free utterances (10 of them general_quirky, e.g. "detaylar", "devam et lütfen"). Versus v1 ID-only zero-shot on the same split (0.8942 / 0.8657), accepted accuracy is unchanged (0.8926) and the end-to-end drop comes from the rejected rows; a v2 ID-only run was not done, so the effect of the description edits alone is not isolated. Caveats: the OOD set is small and mostly LLM-drafted, and a perfect rejection rate on it may reflect easy items rather than a robust detector; one run, one seed; latency, tokens and cost not measurable. Summaries: results/llm_benchmark/runs/llm_codex_valfull_v2_unknown and llm_codex_oodval_v2_unknown; decision metrics: results/llm_benchmark/ood_llm_v2_unknown_validation.json.

### Benchmark adapters
src/benchmark/adapters.py wraps Member 1's predict_baselines (tfidf, textcnn, bilstm) and Member 2's TransformerPredictor (distilberturk, berturk). benchmark_models.py reports predict() latency (tokenization included) and, for adapters with prepare/run_prepared (Transformers), an inference-only latency. All five adapters were run end to end on the real checkpoints on 2026-12-19 using a local, unpushed integration branch (feature/llm-benchmark merged with the baseline and transformer branches). Neural adapters have no inference-only hook.

### Local benchmark results (validation texts, 500 seeded rows, batch 1 unless noted)
Hardware: AMD CPU (AMD64 Family 25 Model 80), 12 logical cores, 14.88 GB RAM, NVIDIA GeForce RTX 3050 Ti Laptop (4 GB), Windows 11, run date 2026-12-19. Python 3.14.5, transformers 5.24.1, scikit-learn 1.9.1, numpy 2.5.4. CPU runs: torch 2.16.0+cpu, 4 threads, fp32, one warm-up call of 20 examples, run twice (suffix _a, _b). GPU runs: separate venv (.venv-gpu, not committed), torch 2.14.1+cu130 (the newest CUDA build available; differs from the CPU torch), driver 621.24, fp32, 4 threads, batch sizes 1/8/16/32, run twice. Run names: bench_<model>_cpu4_{a,b}, bench_<model>_gpu_{a,b}. Timing scope is adapter.predict() wall time per call including tokenization/preprocessing, excluding load and warm-up. The RSS column is one reading at the end of the run (the runner now calls it `rss_end_mb`; the committed benchmark.json files from these runs still use the old key `rss_peak_mb`), not a measured peak. Per-run benchmark.json files (all 18 runs) and the two LLM validation_summary.json files are in results/llm_benchmark/runs/; raw answers, predictions and responses stay in outputs/ (not committed).

CPU, 4 threads, batch 1 (run a; run b in parentheses):
| Model | p50 ms | p95 ms | Throughput /s | Inference-only p50 ms | RSS at end MB | Params | Checkpoint MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| TextCNN | 0.40 (0.39) | 0.45 (0.47) | 2478 (2477) | n/a | 358 | 329,340 | 1.40 |
| BiLSTM | 0.44 (0.43) | 0.54 (0.50) | 1954 (2147) | n/a | 368 | 330,428 | 1.41 |
| TF-IDF | 0.55 (0.54) | 0.62 (0.62) | 1792 (1826) | n/a | 382 | n/a | 21.84 |
| DistilBERTurk | 17.65 (17.27) | 20.95 (19.62) | 55.8 (57.4) | 14.34 (14.29) | 745 | 68,134,716 | 273.31 |
| BERTurk | 32.48 (31.50) | 39.86 (35.71) | 30.2 (31.5) | 28.70 (28.88) | 915 | 110,663,484 | 443.44 |

GPU (RTX 3050 Ti), p50 ms at batch 1 / 8 / 16 / 32 (run a; run b is within about 5% except BiLSTM batch 1 p95), VRAM = torch max allocated:
| Model | b1 | b8 | b16 | b32 | Throughput at b32 /s | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|
| TextCNN | 1.18 | 1.17 | 1.26 | 1.44 | 21210 | 11.3 |
| BiLSTM | 1.08 | 1.45 | 1.68 | 2.01 | 15106 | 27.8 |
| DistilBERTurk | 7.47 | 8.85 | 10.56 | 16.74 | 1836 | 303.9 |
| BERTurk | 11.84 | 14.16 | 17.91 | 31.84 | 996 | 474.0 |

TF-IDF is CPU only. TextCNN and BiLSTM are slower on this GPU than on CPU at batch 1 (kernel launch overhead). GPU table: results/llm_benchmark/gpu/.

Conditions and caveats: laptop plugged in, but the Windows plan was Balanced (no High performance plan was listed) and the machine was not fully idle (about 20% background CPU from the desktop, antivirus and the Claude app; Chrome closed). Treat absolute numbers as indicative. Between runs a and b, p50 differs by at most about 4% for TextCNN/BiLSTM/TF-IDF/Transformers on CPU (BiLSTM throughput 1954 vs 2147 is the largest spread, 10%). Quality columns in results/llm_benchmark/comparison_validation.* are the full validation split (2,033 rows) for local models; LLM rows are either 300-row seeded subsets or full 2,033-row validation runs, and the scope column states which applies to each run (do not compare a 300-row LLM row directly with a full-split local row); the latency column is batch 1 predict() from run a. LLM latency is "not measurable (manual chat run)", is not plotted and must never be mixed with local timings.

### Bugs found while running
- adapters.py read `parameter_count` from Member 1's summary.json, whose key is `parameters`; TextCNN/BiLSTM parameter counts were null. Fixed, test added (NeuralParameterCountTest).
- compare_results.py labelled every timing "local CPU"; it now uses the device recorded in benchmark.json.
- Issue #6 corrections (2026-12-19): the Codex vs BERTurk full-validation accuracy gap is 2.95 points (89.42% vs 86.47%), not 0.3; the 2033/2033 run is labelled "full validation split" in the comparison tables; the warm-up is one call of up to 20 examples, not 20 calls; `rss_peak_mb` was a single end-of-run reading and is now `rss_end_mb`; the manual scorer's `predictions_valid_only.csv` now holds closed-set labels only (UNKNOWN stays in `predictions_all.csv`). The comparison tables also list the UNKNOWN-enabled v2 run (UNKNOWN counted as wrong, so its accuracy is not comparable to the ID-only rows).
- src/evaluation/evaluate.py raises UnicodeEncodeError on a cp1252 Windows console (prints Turkish class names). Not changed (shared evaluator); run with PYTHONUTF8=1.

### Freeze positions for issue #9 (Member 4; posted 2026-12-19, final only when the team closes the issue)
Error policy (as implemented in src/llm/evaluate_llm.py and manual_eval.py): every attempted row is kept with status ok, invalid or error. Invalid means unparsable, a label outside the 60 intents, a conflicting duplicate or (ID-only prompt) UNKNOWN; error means missing answer or failed request. In ID-only scoring, invalid and error rows count as incorrect, are replaced by a placeholder label (false negative for the true class in Macro-F1 over all 60 labels), and coverage is reported next to the score; valid-only numbers are labelled with their coverage and never used as full-split scores. With the UNKNOWN-enabled prompt, a legitimate UNKNOWN on an ID row is a false rejection (counted wrong, reported separately from invalid/error); on an OOD row it is a correct rejection, while invalid and error rows are not rejections and are reported separately. UNKNOWN never enters the closed-set evaluator file (predictions_valid_only.csv). Retries: none for answer quality; a transport failure may be retried and the whole group re-run once, with both attempts logged. No manual correction.
Prompts and model: only runs that used the same prompt text can be compared. Decision (posted on issue #9): freeze prompt v2, zero-shot, in ID-only and UNKNOWN-enabled modes (few-shot showed no clear gain). Member 2 asked on issue #9 for a small v2 ID-only check instead (done 2026-12-19, validation only): same Codex model and scoring policy, same 300 sample IDs as the v1 zero-shot run, UNKNOWN disabled (package codex_val300_v2, run llm_codex_val300_v2_zeroshot): 300 ok, 0 invalid, 0 error; accuracy 0.8867, Macro-F1 (60) 0.7672, versus v1 on the same rows 0.8900 / 0.7647. The two prompts gave the same label on 97% of rows (v2 right and v1 wrong on 2 rows, the reverse on 3): no measurable difference, within noise for 300 rows, one run. The full-validation ID-only result (0.8942) is still a prompt v1 run; v2 on the full split was validated in UNKNOWN mode (accepted accuracy 0.8926); the final test is the first full-split ID-only run with v2 and the report must say so. Primary LLM: Codex gpt-6.3-astra (the model name is read from config.toml, not self-verified; the only model with full-split runs); the Claude sonnet-5-5 subagent run stays a secondary 300-row reference.
Benchmark settings: approve the settings in the runbook below as the project benchmark, with the conditions caveats (Balanced power plan, about 20% background CPU, CPU and GPU runs used different torch builds). Between-run spread was at most about 10% (BiLSTM throughput), small next to the 40-80x gap between the small neural models and the Transformers. A rerun on a High performance plan and an idle machine would tighten the numbers but is unlikely to change any conclusion.
Test split: untouched. Final test runs stay on hold until issue #9 is closed.

### Runbook for the shared benchmark machine
Run all five models on ONE machine (training machines may differ). Proposed settings, pending team approval: CPU, 4 threads, batch 1, the same 500 seeded validation texts (--n-examples 500 --seed 42), one warm-up call of 20 examples (--warmup 20), fp32; GPU batch 1/8/16/32 as a separate run if a GPU exists. Idle machine, plugged in, no other jobs. Verify bundle SHA-256 hashes (done 2026-12-19, see above) against results/baselines/checkpoint_manifest.json and results/transformers/freeze_manifest.json first. Extract both bundles at the repository root (outputs/ paths preserved), then merge or check out a tree that contains Members 1 and 2's inference code.
```bash
python -m pip install -r requirements.txt -r requirements-deep-learning.txt -r requirements-transformer.txt -r requirements-benchmark.txt
for m in tfidf textcnn bilstm distilberturk berturk; do
  python -m src.benchmark.benchmark_models --adapter src.benchmark.adapters:$m --run-name bench_${m}_cpu4 --threads 4 --batch-sizes 1 --n-examples 500
done
python -m src.benchmark.compare_results --split validation --pair tfidf_charwb35_c5_seed42=bench_tfidf_cpu4 --pair textcnn_lr002_seed42=bench_textcnn_cpu4 --pair bilstm_lr002_seed42=bench_bilstm_cpu4 --out results/llm_benchmark
```
Add `--device cuda --batch-sizes 1 8 16 32` for a GPU run (use new run names, e.g. bench_<model>_gpu). TF-IDF is CPU only. GPU runs need a CUDA torch build. Transformer entries in compare_results need their outputs/metrics/<run>/ reports (in Member 2's bundle) and a matching --pair. Record hardware, library versions and run date from benchmark.json.

### Final test run (2026-12-19, after the team freeze)
Same Codex method as the validation runs (gpt-6.3-astra, `codex exec`, read-only sandbox, empty directory, 50 rows per call, answers unchanged, prompt v2 zero-shot). Run once on each package; no tuning on test.

| Run | Rows | Result |
|---|---|---|
| ID-only, full test (`llm_codex_testfull_v2_zeroshot`) | 2974 | 2974 ok, 0 invalid; accuracy 0.8954, Macro-F1 (60) 0.8676 |
| UNKNOWN-enabled, ID test (`llm_codex_testfull_v2_unknown`) | 2974 | **Incomplete**: 224 rows (groups 55-59) got no answer because Codex returned "workspace is out of credits" and retries failed. The scorer counts them as errors. 57 UNKNOWN on 2750 answered rows; end-to-end accuracy 0.8134 includes the 224 failures |
| UNKNOWN-enabled, OOD test (`llm_codex_oodtest_v2_unknown`) | 198 | 198 ok; UNKNOWN on 198/198 (near 99/99, far 99/99); OOD false acceptance 0.0% |

Decision metrics (`results/ood/llm_codex_v2_unknown_test.json`): ID false rejection 1.92%, ID failure rate 7.53% (credit failure), coverage 90.55%, accepted accuracy 0.8983. The ID false-rejection and coverage figures must be read with the 7.53% failure share; rerun groups 55-59 once credits are available to complete the table.
Cost: measured tokens (Codex-reported total per call) 898,938 (ID-only) + 590,397 (UNKNOWN ID, 55 of 60 calls) + 34,116 (OOD) = 1,523,451. No per-token USD price applies to the subscription workspace, so USD cost is unavailable; no value was estimated. Per-call latency was not recorded (4 calls ran in parallel).
The integration runs applied the frozen thresholds from `results/ood/freeze_selection.json` to local ID and OOD test predictions. The Transformers needed a second ID inference pass to export energy-score logits. That pass reused the frozen checkpoints and reproduced the published closed-set metrics exactly. See the [test run history](../FINAL_REPORT.md#test-run-history) and the [final comparison](../../results/final_test/final_comparison.md).

### Not done / depends on others
- Team freeze is confirmed (issue #9). Test runs are done as listed above; the UNKNOWN-enabled ID test run still needs groups 55-59 (224 rows) once Codex credits are available.
- Offline LLM fallback experiment (additional target): not done; needs LLM answers for the routed rows.
