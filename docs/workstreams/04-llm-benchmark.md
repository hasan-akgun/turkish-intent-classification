# Member 4 — Frontier LLM and performance benchmark

Branch: feature/llm-benchmark. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Tasks
- [~] Select at least one accessible frontier LLM; record exact model ID/version, date, access and approved API budget. Store keys in environment variables; do a small validation pilot before paid full runs. (Decision 2026-12-19: no paid API. LLM runs are blind chat/subagent runs on a subscription model; see "Manual chat-based LLM run". Pilot done on claude-sonnet-5-5, self-reported by a subagent; the model for the final run is still to be frozen.)
- [x] Version prompts with all 60 label names and short descriptions. Zero-shot has no examples; few-shot uses a fixed set from train only. Separate ID-only and UNKNOWN-enabled prompts. (src/llm/prompts.py, v1; descriptions pending review by Member 3.)
- [~] Evaluator and scorer implemented. evaluate_llm.py (API path) was smoke-tested with a mock provider only; manual_eval.py scored one real blind run (below). Automatic evaluation with structured intent response, raw response, parsed label, sample_id, tokens, latency and retry/error records. Keep every attempted example; apply the agreed invalid-response policy. No manual correction or silent dropping.
- [~] Skeleton done and tested with a dummy adapter only (src/benchmark/benchmark_models.py); real adapters pending from Members 1/2. Build local benchmark skeleton before checkpoints arrive. Separate loading, warm-up and inference; CPU batch 1 at fixed threads, GPU batch 1 and feasible larger batches if available. Use adapters from model owners.
- [ ] Record p50/p95 latency, throughput, RAM/VRAM where measurable, checkpoint size, hardware and timing scope. Separate tokenizer-inclusive latency, API network/retries and cost. Use actual token counts and dated prices. Mark unavailable measurements explicitly.
- [~] Aggregation script exists (src/benchmark/compare_results.py), OOD input pending Member 3. Aggregate ID metrics from Members 1/2, OOD decisions from Member 3, and LLM results. Produce quality/latency/resource comparison and plots. Freeze prompts and settings before final test.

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
Command: `python -m src.benchmark.compare_results --split validation --paired-llm-run llm_subagent_sonnet55_val300_zeroshot --out results/llm_benchmark`. Local rows use Member 1's bundle baselines_seed42.zip (SHA-256 3af9171a...dea matches checkpoint_manifest.json; the shared evaluator reproduced the three full-validation metrics).

| Model | Accuracy, 300 rows | Macro-F1 (60), 300 rows | Accuracy, 288 non-duplicate rows |
|---|---:|---:|---:|
| LLM (claude-sonnet-5-5 subagent, zero-shot) | 0.8667 | 0.7320 | 0.8611 |
| TF-IDF (charwb35 C5) | 0.7967 | 0.6539 | 0.7882 |
| BiLSTM (lr 0.002) | 0.7333 | 0.6008 | 0.7257 |
| TextCNN (lr 0.002) | 0.7267 | 0.6169 | 0.7153 |

Single seed, single LLM run, validation only. Macro-F1 over 60 classes on 300 rows is noisy (few examples per class); read accuracy first. Transformers are not yet included.

### Benchmark adapters
src/benchmark/adapters.py wraps Member 1's predict_baselines (tfidf, textcnn, bilstm) and Member 2's TransformerPredictor (distilberturk, berturk). benchmark_models.py reports predict() latency (tokenization included) and, for adapters with prepare/run_prepared (Transformers), an inference-only latency. Tested end to end only for TF-IDF (throwaway model, numbers discarded) and with a dummy adapter; the neural and Transformer adapters are untested because checkpoints and torch/transformers were not available in the build environment.

### Runbook for the shared benchmark machine
Run all five models on ONE machine (training machines may differ). Proposed settings, pending team approval: CPU, 4 threads, batch 1, the same 500 seeded validation texts (--n-examples 500 --seed 42), 20 warm-up calls, fp32; GPU batch 1/8/16/32 as a separate run if a GPU exists. Idle machine, plugged in, no other jobs. Verify bundle SHA-256 hashes against results/baselines/checkpoint_manifest.json and results/transformers/freeze_manifest.json first. Extract both bundles at the repository root (outputs/ paths preserved), then merge or check out a tree that contains Members 1 and 2's inference code.
```bash
python -m pip install -r requirements.txt -r requirements-deep-learning.txt -r requirements-transformer.txt -r requirements-benchmark.txt
for m in tfidf textcnn bilstm distilberturk berturk; do
  python -m src.benchmark.benchmark_models --adapter src.benchmark.adapters:$m --run-name bench_${m}_cpu4 --threads 4 --batch-sizes 1 --n-examples 500
done
python -m src.benchmark.compare_results --split validation --pair tfidf_charwb35_c5_seed42=bench_tfidf_cpu4 --pair textcnn_lr002_seed42=bench_textcnn_cpu4 --pair bilstm_lr002_seed42=bench_bilstm_cpu4 --out results/llm_benchmark
```
Add `--device cuda --batch-sizes 1 8 16 32` for a GPU run (use new run names, e.g. bench_<model>_gpu). TF-IDF is CPU only. GPU runs are untested. Transformer entries in compare_results need their outputs/metrics/<run>/ reports (in Member 2's bundle) and a matching --pair. Record hardware, library versions and run date from benchmark.json.

### Not done / depends on others
- Team freeze (checkpoints, prompts, thresholds, error policy, benchmark settings, checkpoint store) pending; no test-split run by anyone.
- CPU/GPU benchmark measurements on real checkpoints: not run.
- Same-subset comparison of the Transformer models on the 300 LLM rows: needs Member 2's validation prediction CSVs (outputs/predictions/transformer_freeze/). Baselines are done, see below.
- UNKNOWN-enabled LLM run on ID + OOD validation: needs Member 3's reviewed data/ood/validation.csv. Disclose that the OOD pool is LLM-drafted and annotator_1 labels are model-assisted.
- Prompt v2 (add Member 3's broad-label notes) not written. Tune on validation only and re-run before freezing.
- Offline LLM fallback experiment: needs LLM answers for the routed rows and Member 3's thresholds.
- Confirm the error policy with Member 3 and Member 2's PR #3 request to review the handoff (see the PR comment).
