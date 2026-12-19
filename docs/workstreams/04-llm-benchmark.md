# Member 4 — Frontier LLM and performance benchmark

Branch: feature/llm-benchmark. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Tasks
- [ ] Select at least one accessible frontier LLM; record exact model ID/version, date, access and approved API budget. Store keys in environment variables; do a small validation pilot before paid full runs.
- [x] Version prompts with all 60 label names and short descriptions. Zero-shot has no examples; few-shot uses a fixed set from train only. Separate ID-only and UNKNOWN-enabled prompts. (src/llm/prompts.py, v1; descriptions pending review by Member 3.)
- [~] Implemented and smoke-tested with a mock provider only (no real API run yet): automatic evaluation with structured intent response, raw response, parsed label, sample_id, tokens, latency and retry/error records. Keep every attempted example; apply the agreed invalid-response policy. No manual correction or silent dropping.
- [~] Skeleton done and tested with a dummy adapter only (src/benchmark/benchmark_models.py); real adapters pending from Members 1/2. Build local benchmark skeleton before checkpoints arrive. Separate loading, warm-up and inference; CPU batch 1 at fixed threads, GPU batch 1 and feasible larger batches if available. Use adapters from model owners.
- [ ] Record p50/p95 latency, throughput, RAM/VRAM where measurable, checkpoint size, hardware and timing scope. Separate tokenizer-inclusive latency, API network/retries and cost. Use actual token counts and dated prices. Mark unavailable measurements explicitly.
- [~] Aggregation script exists (src/benchmark/compare_results.py), OOD input pending Member 3. Aggregate ID metrics from Members 1/2, OOD decisions from Member 3, and LLM results. Produce quality/latency/resource comparison and plots. Freeze prompts and settings before final test.

## Proposed files
src/llm/prompts.py, src/llm/evaluate_llm.py, src/benchmark/benchmark_models.py, src/benchmark/compare_results.py. Coordinate class descriptions and UNKNOWN/error policy with Member 3. Do not change ID evaluator to accept invalid labels without team agreement.

## Handoff and acceptance
Request checkpoint access, model loading instructions, parameter counts, predictions and settings from Members 1/2. Request OOD schema and thresholds from Member 3. Share pilot outputs early. Done when versioned prompts and API evaluator run, raw responses/predictions/token and error records are complete, local CPU benchmark is measured (GPU separate if available), and reproducible ID/OOD quality/resource tables and charts exist. If API budget limits coverage, disclose exact subset and do not compare it as if it were the full test.

## Additional target
After core experiments, evaluate offline LLM fallback using cached predictions: route low-confidence inputs to LLM, permit UNKNOWN, compare quality, OOD false acceptance, routing rate, cost and serial latency against always-LLM. Use validation-selected thresholds only.

## Manual chat-based LLM run (added 2026-12-19)
API runs are replaced by a blind chat run on a subscription model. `python -m src.llm.manual_eval package ...` builds a zip (instructions, utterances without gold labels, PROGRESS.md); `python -m src.llm.manual_eval score ...` scores the pasted answers into outputs/llm/<run>/. Tokens, latency and cost are not measurable in this mode and are reported as unavailable. Only the seeded subset is evaluated and must be reported as a subset. Plumbing verified with simulated answers only; no real model result exists yet.

## Benchmark adapters (added 2026-12-19)
src/benchmark/adapters.py wraps Member 1's predict_baselines (tfidf, textcnn, bilstm) and Member 2's TransformerPredictor (distilberturk, berturk). Tested end to end only for TF-IDF, on a throwaway model retrained locally in a temporary worktree (not Member 1's checkpoint; numbers discarded). TextCNN, BiLSTM and Transformer adapters are untested: no checkpoints or torch/transformers were available. Real measurements still need the team-store checkpoints and a shared hardware/thread setting.
