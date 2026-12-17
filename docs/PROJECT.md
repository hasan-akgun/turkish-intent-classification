# Project context and roadmap

## Research goal
Classify Turkish user utterances into 60 supported intent classes and determine whether small task-specialized models can approach frontier LLM quality while reducing latency, memory and cost. Also measure rejection of unsupported requests (out-of-distribution, OOD). This is closed-set intent classification plus OOD rejection, not open-ended generation or slot filling.

NLP focus: Turkish text processing, intent classification, pretrained language models, OOD and LLM prompting. Deep Learning focus: CNN, RNN and Transformer architectures, training, optimization, regularization and performance comparison.

Research questions: compare ID Macro-F1 and accuracy; evaluate near/far OOD rejection; measure local CPU/GPU inference and API cost/latency separately; if resources allow, evaluate INT8 quantization, teacher-student distillation and LLM fallback. Do not assume small models are faster or equally accurate before measuring.

## Data
Amazon MASSIVE Turkish subset (tr-TR), 60 labels, 16,521 utterances: train 11,514; validation 2,033; test 2,974. Source: https://huggingface.co/datasets/AmazonScience/massive. Official splits are already in data/processed/. Each row has sample_id,text,label. Known cross-split repeated utterances must be disclosed; do not silently alter the benchmark.

## Repository baseline (verified 2026-12-17)
- Data preparation, analysis and inspection scripts in src/data/, label mapping in configs/label_to_id.json, and shared evaluator in src/evaluation/evaluate.py exist.
- src/models/train_neural.py implements TextCNN and BiLSTM with trainable embeddings, AdamW, cross-entropy, clipping, early stopping and validation Macro-F1 checkpoint selection. The implementation is in main via PR #1; the former shared baseline branch was removed.
- Full MASSIVE training results are not verified in the repository. TF-IDF, Transformer fine-tuning, OOD, LLM evaluation and benchmarking remain to be implemented or completed. Recheck actual files and results each session; this snapshot is not a live status tracker.
- Python 3.13 is the documented environment. Use requirements.txt and requirements-deep-learning.txt; verify package and device compatibility before training.

## Ownership and dependencies
Member 1: TF-IDF + Logistic Regression, TextCNN, BiLSTM. Member 2 (Hasan Akgun): DistilBERTurk and BERTurk. Member 3: OOD dataset, scoring, thresholds and evaluation. Member 4: frontier LLM prompting, API evaluation, local benchmarking and aggregated comparison. Members 3 and 4 can build their data and infrastructure while models are being trained; final measurements require model artifacts from Members 1 and 2. All members review OOD labels, contribute to reporting and review each other's outputs.

## Suggested four-week remaining schedule
| Week | Member 1 | Member 2 | Member 3 | Member 4 |
|---|---|---|---|---|
| 1 | TF-IDF and neural pilot | Environment and pilot | Label policy and dataset draft | API pilot and benchmark skeleton |
| 2 | Full training | Fine-tune both encoders | Independent annotation and evaluator | LLM validation and measurement code |
| 3 | Limited ablations and selection | Validation sweep and selection | Validation thresholds | Freeze prompts and benchmark |
| 4 | Frozen test and report | Frozen test and report | Final OOD evaluation | Final comparison and report |

Adapt schedule to actual deadlines, GPU access and API budget. Core delivery: all five local baselines, at least one frontier LLM, OOD and CPU benchmark, final report. Second LLM, GPU measurements, calibration, energy scoring, ONNX/INT8, distillation and offline fallback are additional targets after core work; live UI is optional. Do not sacrifice test integrity to meet deadlines.

Source: four team task reports dated 2026-12-14 and original NLP project proposal. This English guidance updates the reports' obsolete pre-merge Git status and adds a proposed shared integration contract.
