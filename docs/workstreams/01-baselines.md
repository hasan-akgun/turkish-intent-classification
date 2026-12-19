# Member 1 — Classical ML and neural baselines

Branch: feature/classical-neural-baselines. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

[Validation results and handoff instructions](../../results/baselines/README.md)

## Tasks
- [x] Train the word unigram TF-IDF + Logistic Regression reference pipeline on train only. Verify reload, validation predictions, class probabilities and shared evaluation.
- [x] Compare word and character n-grams and a small set of C values using validation macro_f1_60.
- [x] Run existing TextCNN with defaults first: 64-dimensional embeddings, Conv1D kernels 3/5/7, masked global max pooling, dropout, 60-way linear head.
- [x] Run existing BiLSTM under the same protocol: 64-dimensional embeddings, 64 hidden units per direction, packed sequences, dropout, 60-way head. Select best checkpoint by validation macro_f1_60.
- [x] Compare dropout and learning rate against each neural reference, changing one factor per run. Record seed, parameter count, model size, training time and hardware.
- [x] Plot TextCNN train/validation loss, accuracy and Macro-F1 and inspect per-class F1 and validation confusion counts.
- [x] Repeat the learning curve and error analysis for BiLSTM and compare the two neural reference runs with the selected TF-IDF model.
- [x] Load the three selected models for single and batch inference on unlabeled input. Verify class predictions and export confidence and MSP scores.
- [x] Package the selected checkpoints and validation references and verify inference in a clean directory.
- [x] Upload the verified checkpoint archive to Google Drive (reported by Member 1).
- [x] Reproduce all selected validation metrics and reports through the common prediction interface on CPU.
- [x] Document shared errors, vocabulary coverage, duplicate sensitivity and confidence calibration on validation.
- [x] Confirm checkpoint access for Members 3 and 4 and integration with their OOD and benchmark code. Reported in their workstream documentation on 2026-12-19 (`8c9e7e7` and `0b09def`).
- [x] Run final closed-set ID test on the three selected checkpoints after team freeze and Member 1's confirmation of team lead authorization. Verify all 2,974 predictions per checkpoint, save metrics and prepare the [final test handoff](../../results/baselines/final_test/README.md).

## Files
Existing: src/models/train_tfidf.py, src/models/train_neural.py, src/models/predict_baselines.py, src/visualization/training_curves.py. Avoid changing shared evaluator or other members' files without coordination.

## Inference for Members 3 and 4

This adapter is local to the three baselines. Run from the repository root with the project environment active. The default files are local, ignored by Git, and must be supplied separately. Only load trusted checkpoints, particularly joblib files. Keep the corresponding `summary.json` beside each checkpoint for SHA-256 verification.

| Model | Selected checkpoint | Device |
|---|---|---|
| tfidf | `outputs/tfidf/tfidf_charwb35_c5_seed42/model.joblib` | CPU |
| textcnn | `outputs/neural/textcnn_lr002_seed42/best.pt` | CPU or CUDA |
| bilstm | `outputs/neural/bilstm_lr002_seed42/best.pt` | CPU or CUDA |

Load once outside the timed prediction loop. CPU is the default. Use `device="cuda"` for neural GPU inference or `checkpoint=path` for a custom checkpoint location.

```python
from src.models.predict_baselines import load_model, predict, predict_batch

model = load_model("textcnn")
row = predict(model, "yarın sabah saat sekizde beni uyandır", sample_id="demo_01")
rows = predict_batch(
    model,
    ["İstanbul’da yarın hava nasıl?", "bu metni japoncaya çevir"],
    sample_ids=["demo_02", "demo_03"],
    batch_size=2,
)
```

The batch API preserves order. Pass unique nonempty string IDs for joins. Omitted IDs use zero-based string positions within the call. The single-text default ID is `"0"`. Blank or non-string texts retain their ID with `status=invalid` and null scores. Non-finite model output receives `status=error`. Duplicate or missing IDs fail input validation.

Successful records contain the raw top-1 `predicted_label`, maximum class probability `confidence`, `ood_score = 1 - confidence`, `model_version` (model name and checkpoint SHA-256), `sample_id` and `status=ok`. The adapter leaves `accepted` null. Member 3 selects the threshold separately. Member 4 measures latency externally. Calling `predict_batch` includes text processing and output formatting. Neural inputs use the checkpoint vocabulary and length limit.

### Command line and validation check

The input CSV needs UTF-8 `sample_id,text` columns. Other columns are ignored. Use a new output path for each export. For unlabeled input replace the validation path with the desired CSV.

```bash
python -m src.models.predict_baselines --model textcnn --text "yarın sabah saat sekizde beni uyandır"
python -m src.models.predict_baselines --model bilstm --input data/processed/validation.csv --output outputs/inference/bilstm_check.csv --batch-size 64
python -m unittest discover -s tests -p test_predict_baselines.py -v
```

The validation check compares local predictions with the original validation CSVs and skips missing checkpoint/reference pairs. All 2,033 top-1 labels per model matched on CPU. Both neural models also matched on CUDA. Absolute confidence differences stayed below 0.00001. No thresholds or OOD performance were evaluated.

## TF-IDF validation experiments
Run from the repository root with the base requirements installed. Choose a fresh run name for each repeat. The first three runs compare feature sets at C=1. The last two vary C for the feature set with the highest validation macro_f1_60.

```bash
python -m src.models.train_tfidf --run-name tfidf_word1_c1_seed42 --seed 42 --threads 4
python -m src.models.train_tfidf --run-name tfidf_word12_c1_seed42 --analyzer word --ngram-range 1 2 --c 1 --seed 42 --threads 4
python -m src.models.train_tfidf --run-name tfidf_charwb35_c1_seed42 --analyzer char_wb --ngram-range 3 5 --c 1 --seed 42 --threads 4
python -m src.models.train_tfidf --run-name tfidf_charwb35_c0p5_seed42 --analyzer char_wb --ngram-range 3 5 --c 0.5 --seed 42 --threads 4
python -m src.models.train_tfidf --run-name tfidf_charwb35_c5_seed42 --analyzer char_wb --ngram-range 3 5 --c 5 --seed 42 --threads 4
```

| Features | C | macro_f1_60 | macro_f1_present | Accuracy | Fit (s) | Checkpoint (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| word (1,1) | 1 | 0.6732 | 0.6846 | 0.7447 | 5.27 | 4.63 |
| word (1,2) | 1 | 0.6342 | 0.6449 | 0.7108 | 20.88 | 18.91 |
| char_wb (3,5) | 1 | 0.7354 | 0.7479 | 0.8018 | 20.95 | 20.83 |
| char_wb (3,5) | 0.5 | 0.6809 | 0.6924 | 0.7624 | 18.86 | 20.83 |
| char_wb (3,5) | 5 | **0.7965** | 0.8100 | 0.8278 | 26.72 | 20.83 |

Selected `tfidf_charwb35_c5_seed42` on the full 2,033-row validation split. Of these rows, 123 have an exact text match in train. All five pipelines were fitted on train only and reloaded to verify validation predictions. The test split remains unevaluated pending team freeze.

Fit times cover one pipeline fit per configuration on an Intel Core i5-11400H CPU with four threads, Python 3.13.17 and scikit-learn 1.9.1. Checkpoint size includes the vectorizer, classifier and label mapping.

Local artifacts under `outputs/tfidf/<run-name>/` include `model.joblib`, `summary.json` and `validation_probabilities.csv` in numeric label order. The shared evaluator reads `outputs/predictions/<run-name>_validation.csv` and writes reports to `outputs/metrics/<run-name>/`.

## TextCNN reference run

```bash
python -m src.models.train_neural --model textcnn --device cuda --run-name textcnn_default_seed42
python -m src.visualization.training_curves outputs/neural/textcnn_default_seed42
```

The default run used seed 42, batch size 64, learning rate 0.001, dropout 0.3, a minimum token frequency of 2 and a 40-token limit. No train or validation text was truncated. The best validation macro_f1_60 occurred at epoch 12 of 12. Early stopping did not trigger.

| Accuracy | macro_f1_60 | macro_f1_present | Parameters | Training loop (s) | Checkpoint (MiB) |
|---:|---:|---:|---:|---:|---:|
| 0.7383 | 0.6940 | 0.7058 | 329,340 | 14.91 | 1.34 |

Training used a GeForce GTX 1650 with PyTorch 2.7.1+cu118. The loop includes epoch validation and checkpoint writes. Its duration and the CPU TF-IDF fit time have different scopes. Reloading `outputs/neural/textcnn_default_seed42/best.pt` on CPU reproduced all 2,033 validation labels. The run directory also contains `summary.json`, `history.csv` and `training_curves.png`.

TextCNN classified 595 of 954 validation utterances with at least one unknown token correctly, compared with 906 of 1,079 without unknown tokens. These are descriptive subgroups. The most frequent confusion was `qa_factoid` predicted as `general_quirky` (15 cases). No test results were used.

## BiLSTM reference run

```bash
python -m src.models.train_neural --model bilstm --device cuda --run-name bilstm_default_seed42
python -m src.visualization.training_curves outputs/neural/bilstm_default_seed42
```

The BiLSTM run used the same trainer, device, vocabulary and hyperparameters as TextCNN. A pilot on 128 training examples verified weight updates in both directions and that changing tokens beyond the supplied sequence lengths had no effect. Epoch 12 of 12 had the best validation macro_f1_60. No training or validation utterances were truncated.

| Accuracy | macro_f1_60 | macro_f1_present | Parameters | Training loop (s) | Checkpoint (MiB) |
|---:|---:|---:|---:|---:|---:|
| 0.7482 | 0.6982 | 0.7100 | 330,428 | 18.84 | 1.34 |

Reloading `outputs/neural/bilstm_default_seed42/best.pt` on CPU reproduced all 2,033 validation labels. BiLSTM classified 607 of 954 utterances with unknown tokens and 914 of 1,079 with only known tokens correctly. Its most frequent confusion was `qa_factoid` predicted as `general_quirky` (14 cases).

## Preliminary validation comparison

Both neural models correctly classified 1,403 examples. Only BiLSTM was correct on 118, only TextCNN on 98, and both missed 414. With one seed and default neural settings, BiLSTM led TextCNN by 0.41 percentage points in macro_f1_60. The selected character TF-IDF model led BiLSTM by 9.84 points after five configurations. These are validation results before neural tuning and team freeze.

## Neural hyperparameter comparison

Each variant changed one setting relative to its own reference. All runs used the same train-only vocabulary and validation split, seed 42, AdamW, batch size 64, patience 3, up to 12 epochs and a GeForce GTX 1650. Each configuration passed a 128-example training pilot. Run the following from the repository root with a fresh name when repeating a run.

```bash
python -m src.models.train_neural --model textcnn --device cuda --run-name textcnn_nodropout_seed42 --dropout 0
python -m src.models.train_neural --model bilstm --device cuda --run-name bilstm_nodropout_seed42 --dropout 0
python -m src.models.train_neural --model textcnn --device cuda --run-name textcnn_lr002_seed42 --learning-rate 0.002
python -m src.models.train_neural --model bilstm --device cuda --run-name bilstm_lr002_seed42 --learning-rate 0.002
```

| Model | Learning rate | Dropout | Best epoch | macro_f1_60 | macro_f1_present | Accuracy | Training loop (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TextCNN | 0.001 | 0.3 | 12 | 0.6940 | 0.7058 | 0.7383 | 14.91 |
| TextCNN | 0.001 | 0.0 | 12 | 0.6705 | 0.6818 | 0.7157 | 14.81 |
| TextCNN | 0.002 | 0.3 | 12 | **0.7199** | 0.7321 | 0.7536 | 14.70 |
| BiLSTM | 0.001 | 0.3 | 12 | 0.6982 | 0.7100 | 0.7482 | 18.84 |
| BiLSTM | 0.001 | 0.0 | 12 | 0.6893 | 0.7009 | 0.7403 | 18.49 |
| BiLSTM | 0.002 | 0.3 | 11 | **0.7123** | 0.7244 | 0.7634 | 18.79 |

Selected `textcnn_lr002_seed42` and `bilstm_lr002_seed42` by validation macro_f1_60. Both retained dropout 0.3. The learning rate increase improved macro_f1_60 by 2.58 and 1.42 percentage points respectively, calculated before rounding. The three TextCNN checkpoints each contain 329,340 parameters and the three BiLSTM checkpoints each contain 330,428. All checkpoints are approximately 1.34 MiB.

Each run completed 12 epochs. CPU reload reproduced all 2,033 validation labels for each checkpoint. For the selected BiLSTM run, the score fell from 0.7123 at epoch 11 to 0.7089 at epoch 12. These are single-seed validation results pending team freeze. The test split remains unevaluated.

## Existing commands
```bash
python -m pip install -r requirements-deep-learning.txt
python -m src.models.train_neural --model textcnn
python -m src.models.train_neural --model bilstm
python -m src.models.train_neural --model textcnn --dropout 0 --run-name textcnn_no_dropout
```
After team freeze, use the [final evaluation instructions](../../results/baselines/README.md#final-id-evaluation-after-team-freeze) to evaluate all three selected checkpoints. CPU is the proposed device for the common prediction interface.

## Handoff and acceptance
Member 3 needs loaders, confidence and optionally logits for ID/OOD. Member 4 needs checkpoint access, prediction CSVs, parameter counts, size, timing and commands. Done when TF-IDF code, all three model results, neural best.pt/history.csv/summary.json, learning curves, evaluator reports and reproducible inference are available. Document blockers instead of marking unfinished work done.

## Team annotation support

On 2026-12-19, Member 1 approved an AI-assisted annotation draft for all 457 shuffled examples from the Member 3 workbook at commit `8c9e7e7`. The draft contains 214 near, 225 far and 18 ambiguous suggestions. The Excel workbook, compatible `row_id,text,label` CSV and provenance JSON are available for separate handoff to Member 3. The original blank sheet is preserved. The draft approval does not establish independent blind human annotation or verified per-row human review. Member 3 retains ownership of the OOD pool, review decisions and dataset freeze.
