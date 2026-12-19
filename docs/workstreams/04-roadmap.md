# Member 4 roadmap (reviewed 2026-12-19)

Based on all four remote branches (main, classical-neural-baselines, ood-detection, transformer-models) and their handoff documents. Nothing below is a measured result unless stated.

## Repository state found
- main contains only Member 2's first DistilBERTurk work (PR #2). Member 1 (branch classical-neural-baselines), Member 2's later work (transformer-models) and Member 3 (ood-detection) are not merged. Final integration order is a team decision.
- Member 1 validation (selected runs): TF-IDF acc 0.8278 / macro_f1_60 0.7965, TextCNN 0.7536 / 0.7199, BiLSTM 0.7634 / 0.7123. Checkpoint bundle baselines_seed42.zip (SHA-256 in results/baselines/checkpoint_manifest.json) is on Member 1's Google Drive; recipient access unconfirmed.
- Member 2 validation: DistilBERTurk acc 0.8475 / 0.7792, BERTurk acc 0.8647 / 0.8248 (seed 42, lr 3e-5, bs 16). Bundle transformer-freeze-2026-12-18.zip is on Member 2's machine; team store pending. Transformer input is capped at 20 tokens.
- Member 3: annotation policy v0.2, 457-row candidate pool, MSP/energy detection and OOD evaluator exist. No validation.csv/test.csv yet. annotator_1 labels are model-assisted (LLM), annotator_2 and adjudication are empty. Open questions include code/writing tasks as far OOD, the ID acceptance target (draft 95%), and UNKNOWN/invalid handling with Member 4.
- Team freeze (checkpoints, prompts, thresholds, error policy, benchmark settings) is pending; the test split is untouched by everyone.
- Duplicates: 123/2033 validation rows (6.1%) and 153/2974 test rows (5.1%) have an exact text match in train; some conflict in label. Report results with and without them.

## Member 4 status
Done (tested on mock/dummy data or a throwaway model only unless noted): versioned prompts v1, API evaluator with budget guards, manual chat package + scorer, benchmark skeleton and adapters (TF-IDF end-to-end only), comparison script.
Measured: one blind subagent run, claude-sonnet-5-5 (self-reported), validation, 300-row seeded subset, zero-shot ID-only: accuracy 0.8667, macro_f1_60 0.7320, coverage 1.0. 12 of the 300 rows are train duplicates (all correct); 288 non-duplicates: 0.8611. No latency, token or cost values exist for this run.
Compatible with Member 3: evaluate_ood.py reads sample_id, predicted_label (UNKNOWN = rejection) and status ok/invalid/error; our outputs use the same fields.

## Roadmap
| # | Step | Needs | Owner | Status |
|---|---|---|---|---|
| 1 | Prompt v2: add Member 3's broad-label notes (general_quirky, qa_factoid, calendar_set, iot_*, calls, restaurant booking) to label descriptions; keep v1 results as history. Tune on validation only | none | Member 4 | ready |
| 2 | Paired comparison: score every local model on the same 300 LLM rows (filter validation prediction CSVs by sample_id) and report full-validation numbers separately | local prediction CSVs (bundles) | Member 4 | ready once bundles are available |
| 3 | Agree benchmark settings (proposal: CPU, 4 threads, batch 1, same 500 validation texts, 20 warm-up calls, fp32; GPU batch 1/8/16/32 separately if available) and the machine that runs ALL models | Members 1, 2 | team | open |
| 4 | Run benchmark_models for tfidf, textcnn, bilstm, distilberturk, berturk on that machine (the sandbox has 2 cores and no torch, so it is not suitable) and aggregate with compare_results | bundles, step 3, torch/transformers installed | Member 4 or the machine owner | blocked |
| 5 | Agree error policy: invalid/error LLM answers count as incorrect, kept in all tables; UNKNOWN spelled UNKNOWN | Member 3 | team | open |
| 6 | UNKNOWN-enabled LLM run on ID validation + OOD validation (same texts as local models) and decision-rate comparison; disclose that OOD drafts and annotator_1 labels were LLM-assisted (possible bias if the same model family is evaluated) | reviewed data/ood/validation.csv | Member 4, Member 3 | blocked |
| 7 | Freeze prompts, subset definition, model name/date, benchmark settings in a manifest | steps 1-6 | team | open |
| 8 | Final run on test: LLM on the agreed subset (or full split if resources allow), local models via shared evaluator, final tables and plots. No retuning | freeze | all | blocked |
| 9 | Extra target: offline LLM fallback with validation-selected thresholds (route low-confidence rows to cached LLM answers; compare quality, OOD false acceptance, routing rate and serial latency vs always-LLM). Needs LLM answers for the routed rows | LLM answers on validation rows, Member 3 thresholds | Member 4 | optional |
| 10 | Report section: methods, limits (open-weight vs frontier, subset size, chat run without latency/cost, duplicates, model-assisted OOD labels) | all | all | late |

## Decisions needed from the user
1. Which machine runs the shared CPU benchmark and who provides the checkpoint bundles there.
2. Whether to spend more session usage on LLM runs (e.g. the validation OOD run, a few-shot variant, a larger subset, the test subset). The AGENTS rules ask for an agreed resource budget first.
3. Whether the user's own Claude chat run is wanted as a second measurement.
