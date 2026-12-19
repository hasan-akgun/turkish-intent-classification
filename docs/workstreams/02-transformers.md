# Member 2 — Transformer models (Hasan Akgun)

Branch: feature/transformer-models. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Goal
Fine-tune lightweight DistilBERTurk and stronger BERTurk encoders on the same 60-class task. Compare quality, size and efficiency; do not assume the larger model wins.

## Tasks
- [x] Verify the DistilBERTurk model revision and matching tokenizer. Check GPU availability and run a small train/validation pilot before full training.
- [x] Implement one reusable Transformer training CLI for both models. Read existing CSVs, use exact numeric label_to_id mapping and inverse id2label, tokenize using the model's tokenizer, apply padding/truncation and attention masks. Choose max length from train length distribution and record truncation.
- [x] Fine-tune DistilBERTurk with a 60-class classification head on train. Select the best checkpoint by validation Macro-F1 over 60 labels and record the configuration.
- [x] Fine-tune BERTurk using the same splits and evaluator, with comparable tuning budget. Compare per-class F1/confusion matrices with the smaller encoder.
- [x] Run a small validation-only learning-rate and batch-size sweep. Record parameters, checkpoint size, training time and learning curves.

- [x] Repeat the selected configurations with three seeds and summarize validation Macro-F1.
- [x] Save checkpoint and tokenizer together. Verify independent reload and arbitrary unlabeled text inference, including OOD inputs. Export one ID prediction per sample, maximum softmax confidence and optional ordered logits.

- [x] Select the final checkpoints on validation and prepare the Member 2 freeze manifest and handoff.

- [x] Share the selected checkpoint bundle with the team.

- [x] Confirm the combined team freeze and record it in the freeze manifest.

- [x] Run both frozen Transformer checkpoints on the official closed-set test split and record the shared-evaluator results after explicit authorization.

## Implementation files
- src/models/train_transformer.py — shared fine-tuning entry point and validation prediction export.
- src/models/predict_transformer.py — offline checkpoint reload and batch inference for unlabeled CSVs or Python callers.
- The trainer pins each model and its matching tokenizer to the same revision and records the selection in `summary.json`.
- requirements-transformer.txt — transformer dependencies, installed after base requirements.
Keep existing neural baselines and shared evaluator intact. Coordinate any common adapter with Members 1, 3 and 4.

## Start
```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-deep-learning.txt
python -m pip install -r requirements-transformer.txt
```

Verified on Windows with Python 3.13.1, PyTorch 2.11.0+cu128 and Transformers 5.24.1. For CUDA, install the compatible PyTorch wheel before the transformer requirements.

```powershell
python -m src.models.train_transformer --pilot --run-name distilberturk_pilot_pinned --device cuda
python -m src.models.train_transformer --model berturk --pilot --run-name berturk_pilot_pinned --device cuda --batch-size 16
```

The pilot completed one epoch on 128 training and 64 validation examples. An independent offline load of the saved checkpoint and tokenizer reproduced the exported validation predictions and confidences. Use a fresh run name for each repeat.

The BERTurk pilot (`berturk_pilot_pinned`) completed one epoch on 128 training and 64 validation examples at batch size 16 on an RTX 3050 Laptop GPU. Peak PyTorch CUDA allocation was 2.09 GiB. A CPU pilot (`distilberturk_shared_cli_pilot`) also completed using the default model and cached weights. Both pilots saved checkpoints and tokenizers and exported 64 validation predictions. Both tokenizers gave a 20-token cap and 0.87% training truncation using the full training length distribution. Pilot runs are smoke tests on sampled data. Use the shared evaluator on full validation exports for model comparisons.

The full DistilBERTurk run `distilberturk_full_seed42_bs16` completed on 2026-12-18 using trainer commit `9c3793f`, AdamW at `2e-5`, batch size 16, three epochs, seed 42 and a 20-token cap on CUDA. Epoch 3 had the highest validation Macro-F1 over 60 labels (0.7350), with 83.37% accuracy and 0.6450 loss. The trainer took 200.82 seconds wall-clock and peaked at 1.29 GiB of PyTorch CUDA allocation. The checkpoint, run history and validation outputs are under the ignored `outputs/` directory. The test split remains unused for this run.

### Full BERTurk validation run

From the repository root, run with the same optimizer, learning rate, batch size, epochs, seed and PyTorch CPU thread count as the DistilBERTurk run. The command below uses the pinned BERTurk files cached during the pilot.

```powershell
$env:HF_HOME = Join-Path $PWD.Path '.venv/huggingface'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m src.models.train_transformer --model berturk --run-name berturk_full_seed42_bs16 --device cuda --epochs 3 --batch-size 16 --learning-rate 2e-5 --seed 42 --threads 4
```

BERTurk completed on 2026-12-18 with trainer commit `4ab2764` and model/tokenizer revision `b6e1de16c983e0f2c70664591ea3f22810072608`. The run used the RTX 3050 Laptop GPU and the Windows environment above. Both runs used 11,514 training examples and 2,033 validation examples, with a 20-token cap and 0.87% training truncation. Epoch 3 was selected for both by validation Macro-F1 over all 60 labels. The test split was unused.

| Validation metric | DistilBERTurk | BERTurk | BERTurk change |
|---|---:|---:|---:|
| Macro-F1 (all 60 labels) | 0.7350 | 0.8055 | +0.0705 |
| Macro-F1 (59 present labels) | 0.7475 | 0.8192 | +0.0717 |
| Accuracy | 83.37% | 86.23% | +2.85 pp |
| Errors | 338 | 280 | -58 |

BERTurk was correct on 116 examples DistilBERTurk missed and missed 58 examples DistilBERTurk got right. Per-class F1 improved for 38 of the 59 present labels, fell for 12 and tied for nine. The largest gains were for `audio_volume_down` (0.000 to 0.875, support 8), `music_settings` (0.000 to 0.750, support 8), and `iot_hue_lighton` (0.000 to 0.600, support 5). The largest drop was for `iot_wemo_off` (0.889 to 0.667, support 5). `audio_volume_other` had no validation examples. These results are from one matched seed.

| Actual intent | Predicted intent | DistilBERTurk errors | BERTurk errors |
|---|---|---:|---:|
| `music_settings` | `play_music` | 6 | 0 |
| `audio_volume_down` | `audio_volume_up` | 6 | 1 |
| `qa_factoid` | `general_quirky` | 9 | 6 |
| `general_quirky` | `qa_factoid` | 5 | 10 |
| `general_quirky` | `qa_definition` | 6 | 8 |

The shared evaluator wrote each run's `validation_metrics.json`, `validation_class_report.csv` and `validation_confusion_matrix.csv` under `outputs/metrics/<run-name>/`. The comparison CSVs under `outputs/metrics/transformer_validation_comparison/` give per-intent F1 and signed matrix differences (BERTurk minus DistilBERTurk, actual intent on rows and predicted intent on columns). Full validation predictions are under `outputs/predictions/`.

BERTurk used 110,663,484 parameters, a 443,436,759-byte checkpoint including the tokenizer, 277.48 seconds in the trainer's epoch loop and 2.09 GiB peak PyTorch CUDA allocation. DistilBERTurk used 68,134,716 parameters, 273,310,619 checkpoint bytes, 182.84 seconds in the epoch loop and 1.29 GiB peak allocation. The BERTurk command took 301.28 seconds end to end. Checkpoints, summaries and epoch histories are under `outputs/transformer/<run-name>/`.

### Validation-only learning-rate and batch-size sweep

The sweep reused each encoder's `2e-5` / batch 16 baseline and trained two alternatives per encoder. The learning-rate run used `3e-5` / batch 16, and the batch-size run used `2e-5` / batch 32. Each new run used the same pinned encoder and tokenizer, AdamW, seed 42, four PyTorch CPU threads, three epochs, CUDA and the official train and validation splits. Batch size 32 changes the number of optimizer steps per epoch. The sweep did not combine the two alternative settings or use the test split.

The estimate was 15–19 minutes on the RTX 3050 Laptop GPU, based on the previous 200.82-second and 301.28-second runs. Before the full runs, both encoders completed a one-epoch CUDA smoke test at batch size 32 and learning rate `3e-5` on 128 training and 64 validation examples. Peak PyTorch CUDA allocations were 1.30 GiB for DistilBERTurk and 2.10 GiB for BERTurk. Pilot scores were excluded from selection.

From the repository root, with the pinned weights already cached, the four full commands can be reproduced as follows. Use new run names when repeating the sweep.

```powershell
$env:HF_HOME = Join-Path $PWD.Path '.venv/huggingface'
$env:HF_HUB_OFFLINE = '1'
foreach ($model in 'distilberturk', 'berturk') {
    .\.venv\Scripts\python.exe -m src.models.train_transformer --model $model --run-name "${model}_sweep_lr3e5_bs16_seed42" --device cuda --epochs 3 --batch-size 16 --learning-rate 3e-5 --seed 42 --threads 4
    .\.venv\Scripts\python.exe -m src.models.train_transformer --model $model --run-name "${model}_sweep_lr2e5_bs32_seed42" --device cuda --epochs 3 --batch-size 32 --learning-rate 2e-5 --seed 42 --threads 4
}
```

On 2026-12-18, all four new runs completed with trainer commit `1703db4`. The four commands took 726.53 seconds (12m 7s) end to end, including 682.07 seconds in the trainers' epoch loops. The earlier estimate included both pilots. Each full run used 11,514 train and 2,033 validation examples and a 20-token cap. Epoch 3 had the highest validation Macro-F1 over 60 labels in all six runs.

| Encoder | Learning rate | Batch | Validation Macro-F1 by epoch | Validation accuracy | Epoch-loop time | Command time |
|---|---:|---:|---|---:|---:|---:|
| DistilBERTurk | `2e-5` | 16 | 0.4826, 0.6777, 0.7350 | 83.37% | 182.84 s | 200.82 s |
| DistilBERTurk | `3e-5` | 16 | 0.6002, 0.7176, **0.7792** | 84.75% | 143.31 s | 154.56 s |
| DistilBERTurk | `2e-5` | 32 | 0.3122, 0.5964, 0.6942 | 81.85% | 100.82 s | 111.41 s |
| BERTurk | `2e-5` | 16 | 0.7122, 0.7916, 0.8055 | 86.23% | 277.48 s | 301.28 s |
| BERTurk | `3e-5` | 16 | 0.7687, 0.8004, **0.8248** | 86.47% | 250.90 s | 262.21 s |
| BERTurk | `2e-5` | 32 | 0.6481, 0.7667, 0.7870 | 85.88% | 187.04 s | 198.36 s |

The seed-42 sweep selected `3e-5` / batch 16 for both models. Improvements over the original configurations were 0.0442 and 0.0193 Macro-F1 for DistilBERTurk and BERTurk, respectively. Parameter counts and checkpoint sizes matched the original runs. Peak PyTorch CUDA allocations were 1.29–1.30 GiB for DistilBERTurk and 2.09–2.10 GiB for BERTurk. These command timings measure training and evaluation wall time on the sweep host. The inference benchmark has its own workload and timing protocol.

The six full prediction exports were checked against the official validation IDs and had one row per ID. Recomputed shared-evaluator metrics matched the saved metrics and selected-epoch scores. The local sweep comparison CSV, per-command timings and commands are under `outputs/transformer/validation_sweep_seed42/`. Per-run epoch histories, checkpoint/tokenizer pairs, predictions and evaluator reports use the existing transformer output paths.

### Three-seed validation repeat

Repeat the validation-selected `3e-5` / batch 16 configuration with seeds 43 and 44 for each encoder. Keep the pinned weights, official train and validation splits, three epochs, CUDA and four PyTorch CPU threads from seed 42. Each run starts from its pinned pretrained encoder. The trainer chooses the checkpoint with the highest validation Macro-F1 over all 60 labels. Compute the mean and sample standard deviation (denominator `n - 1`) from the three selected-checkpoint scores per encoder. This repeat does not retune the configuration or use the test split.

The estimate was 14–17 minutes on the RTX 3050 Laptop GPU. Two repetitions of the measured seed-42 commands (154.56 seconds for DistilBERTurk and 262.21 seconds for BERTurk) give 13m 54s before smoke checks. Both encoders passed a seed-43 CUDA smoke test with one epoch on 128 train and 64 validation examples. The smoke scores are excluded from the aggregate.

```powershell
$env:HF_HOME = Join-Path $PWD.Path '.venv/huggingface'
$env:HF_HUB_OFFLINE = '1'
foreach ($seed in 43, 44) {
    foreach ($model in 'distilberturk', 'berturk') {
        .\.venv\Scripts\python.exe -m src.models.train_transformer --model $model --run-name "${model}_repeat_lr3e5_bs16_seed$seed" --device cuda --epochs 3 --batch-size 16 --learning-rate 3e-5 --seed $seed --threads 4
    }
}
```

All four repeats completed on 2026-12-18 at trainer commit `e4f08f5`. Their combined command wall time was 839.34 seconds (13m 59s), plus about 21 seconds for the two pilots. The repeats spent 794.12 seconds in the trainer epoch loops. Every full run selected epoch 3 by validation Macro-F1. Recomputed scores using the shared evaluator matched the saved results on all 2,033 validation samples per run.

| Encoder | Seed 42 | Seed 43 | Seed 44 | Mean Macro-F1 | Sample SD |
|---|---:|---:|---:|---:|---:|
| DistilBERTurk | 0.77920 | 0.76178 | 0.77341 | 0.77146 | 0.00887 |
| BERTurk | 0.82482 | 0.82090 | 0.81825 | 0.82133 | 0.00331 |

Seed 42 also informed configuration selection in the sweep. The aggregate describes seed variability on the same validation split. Per-seed results, aggregate statistics, commands and timings are in `outputs/transformer/validation_seed_repeats/`. Each run's checkpoint, tokenizer, epoch history and evaluator outputs use the existing output paths.

## Run inference from a saved checkpoint

Give collaborators the run directory's `best/` and `summary.json` together. The inference command loads the tokenizer and weights from `best/` and uses the training run's recorded maximum sequence length. Use the run name as the checkpoint identifier and keep the accompanying summary for the pinned model revision.

```powershell
$run = 'berturk_full_seed42_bs16'  # Or distilberturk_full_seed42_bs16
$predictions = "outputs/predictions/${run}_reload_validation.csv"
python -m src.models.predict_transformer --run-dir "outputs/transformer/$run" --input data/processed/validation.csv --output $predictions
python -m src.evaluation.evaluate --split validation --predictions $predictions --model-name "${run}_reload"
```

For arbitrary text, supply a UTF-8 CSV with `sample_id,text` and unique sample IDs. Additional input columns are ignored. The output preserves input order and includes `sample_id`, `predicted_label`, `confidence`, `model_version`, and `status`. Confidence is maximum softmax over the 60 intents. Member 3 can use it directly for MSP. Add `--include-logits` for `logit_<intent>` columns ordered by numeric label ID. For benchmarking, Member 4 can instantiate `src.models.predict_transformer.TransformerPredictor(run_dir, device="cpu")` outside the timed section and call `.predict(frame, batch_size=1)` for tokenizer-inclusive predictions. The CLI defaults to four PyTorch threads and accepts `--device cuda`.

On 2026-12-18, offline reloads of both full runs reproduced all 2,033 validation labels per model and matched the original shared-evaluator metrics. DistilBERTurk on CUDA reproduced confidence exactly. BERTurk on CPU differed by at most `3.9e-6` from the original CUDA confidence. A three-row unlabeled Turkish smoke test exercised both models on CPU, including unsupported requests and an input longer than the training token cap. It verified row order, leading-zero IDs, all 60 logit columns and softmax consistency. The reload predictions and evaluator reports are under `outputs/predictions/transformer_reload/` and `outputs/metrics/<run-name>_reload/`.

Final ID test evaluation requires a team freeze. Final OOD evaluation also requires Member 3's reviewed splits and validation-selected thresholds. Cross-model speed comparisons require Member 4's common benchmark workload and timing settings.

## Handoff and acceptance

Seed 42, epoch 3 had the highest validation Macro-F1 for both encoders. The [freeze manifest](../../results/transformers/freeze_manifest.json) records the exact selections, provenance, and file hashes. The [handoff for Members 3 and 4](../../results/transformers/HANDOFF.md) links to the checkpoint bundle shared with the team on WhatsApp and provides validation OOD scoring commands and benchmark loading instructions. The authorized Member 2 closed-set test runs are complete. Any additional final test execution requires explicit authorization.

## Final closed-set test results

On 2026-12-19, the shared evaluator scored both frozen seed 42, epoch 3 checkpoints on all 2,974 official MASSIVE tr-TR test examples. Inference ran offline on CUDA with batch size 16 and four PyTorch threads. Each export contained exactly one prediction per official test ID.

| Model | Test examples | Correct | Accuracy | Macro-F1 (60 labels) | Macro-F1 (59 present labels) |
|---|---:|---:|---:|---:|---:|
| DistilBERTurk | 2,974 | 2,537 | 85.31% | 0.7702 | 0.7833 |
| BERTurk | 2,974 | 2,576 | 86.62% | 0.8242 | 0.8382 |

The [results record](../../results/transformers/final_test_results.json) includes the exact commands, environment, and file hashes. Prediction CSVs, per-class reports, confusion matrices, and checkpoint files remain in local `outputs/`.

## Additional target after core delivery
If time permits, coordinate with Member 1/3/4 on teacher-student distillation and ONNX/INT8. Choose teacher by validation performance, freeze it, cache train-only logits, compare standard vs distilled student at equal training budget. For INT8, verify FP32 ONNX parity before quantization and reselect OOD thresholds on validation. Do not let these targets delay core delivery.
