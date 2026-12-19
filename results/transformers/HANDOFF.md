# Transformer checkpoint handoff for Members 3 and 4

Member 2 selected the highest validation Macro-F1 checkpoint for each encoder from the three seeds at learning rate `3e-5` and batch size 16. Both selected checkpoints are from seed 42, epoch 3. The team freeze is pending, and the test split remains reserved until the team agrees.

| Model | Run and checkpoint ID | Validation Macro-F1 (60 labels) | Validation accuracy | Parameters | Checkpoint bytes |
|---|---|---:|---:|---:|---:|
| DistilBERTurk | `distilberturk_sweep_lr3e5_bs16_seed42` | 0.77920 | 84.75% | 68,134,716 | 273,310,619 |
| BERTurk | `berturk_sweep_lr3e5_bs16_seed42` | 0.82482 | 86.47% | 110,663,484 | 443,436,759 |

The [freeze manifest](freeze_manifest.json) records the pinned model/tokenizer revisions, selection scores, training commands, software versions, run paths, file sizes and SHA-256 hashes. Both offline CUDA reloads reproduced all 2,033 validation labels, confidence values and evaluator metrics. Both selected checkpoints passed a CPU batch-1 smoke check on three unlabeled Turkish inputs with ordered logits.

## Get the artifacts

Member 2 shared the v2 checkpoint bundle with the team on WhatsApp. Anyone with the Drive link can view it. The archive size and SHA-256 reported by Drive match the freeze manifest. [Download the checkpoint bundle](https://drive.google.com/file/d/1xcfdLmdvtZqPjidzD6daaNjPEeSBX0_n/view)

Use a checkout that includes `src/models/predict_transformer.py` and the official `configs/label_to_id.json`. Verify the downloaded archive against `handoff_bundle.sha256` in the manifest, then extract it at the repository root. Preserve the `outputs/` paths inside the ZIP.

Each `outputs/transformer/<run>/` contains `best/` with the weights and tokenizer, `summary.json` with the token limit and training metadata, and `history.csv`. The bundle also contains ID validation predictions in `outputs/predictions/transformer_freeze/` and JSON metrics, per-class reports, and confusion matrices in `outputs/metrics/<run>_freeze_reload/`.

## Member 3 · Validation OOD scoring

The bundle contains `outputs/predictions/transformer_freeze/<run>_validation_logits.csv` for each selected checkpoint. Each file has all 2,033 ID validation examples and 60 raw `logit_<intent>` columns in ascending numeric label ID order. Use those files as `--id-val` for energy scoring. The original `<run>_validation.csv` files are also available for MSP. Both exports reproduced the original ID validation labels, confidences and shared-evaluator metrics. To reproduce the ID exports, use the inference command below with `--input data/processed/validation.csv` and a new output path.

When the reviewed OOD validation CSV is available, run the same selected checkpoints on its `sample_id,text` columns. The example exports logits for energy scoring and also includes the confidence used by MSP. Additional columns such as `ood_type` and `group_id` stay in the OOD dataset and can be joined by `sample_id`.

```powershell
$env:HF_HUB_OFFLINE = '1'
foreach ($model in 'distilberturk', 'berturk') {
    $run = "${model}_sweep_lr3e5_bs16_seed42"
    python -m src.models.predict_transformer --run-dir "outputs/transformer/$run" --input data/ood/validation.csv --output "outputs/predictions/transformer_freeze/${run}_ood_validation_logits.csv" --device cuda --batch-size 16 --threads 4 --include-logits
}
```

Set `--device cpu` for CPU inference. The CSV preserves input order and supplies `sample_id`, `predicted_label`, `confidence`, `model_version`, and `status`. The `confidence` field contains the maximum softmax probability. Compute the OOD score as `1 - confidence`. `--include-logits` adds `logit_<intent>` columns in numeric label ID order. Record a separate threshold for each checkpoint using ID and OOD validation and the agreed ID acceptance target. Keep raw predictions and rejection decisions separately. The reviewed splits, acceptance target and thresholds are pending in the team freeze.

## Member 4 · Local benchmarking and comparison

Use the manifest's `run_dir` and checkpoint ID, file sizes, parameter counts, training durations and validation metrics in the comparison. Load each checkpoint once outside the timed section. The Python adapter accepts a DataFrame with `sample_id,text` and can be reused for warm-up and measurement.

```python
import torch

from src.models.predict_transformer import TransformerPredictor

torch.set_num_threads(4)  # Use the agreed shared thread setting.
predictor = TransformerPredictor(run_dir, device="cpu")
predictions = predictor.predict(batch_frame, batch_size=1)
```

`predict` includes tokenization, model execution, softmax, and result assembly. For inference-only timings, tokenize fixed batches before timing the model forward pass under `torch.inference_mode()`. Synchronize CUDA around GPU timings. Record cold load separately and compare models under the same hardware, device, thread count, precision, workload, batch sizes and warm-up settings. The transformer input is capped at 20 tokens. Use the common validation workload for preliminary checks. Shared benchmark settings, LLM prompts and invalid-response policy remain open for team approval.
