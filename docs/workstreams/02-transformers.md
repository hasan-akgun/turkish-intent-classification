# Member 2 — Transformer models (Hasan Akgun)

Branch: feature/transformer-models. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Goal
Fine-tune lightweight DistilBERTurk and stronger BERTurk encoders on the same 60-class task. Compare quality, size and efficiency; do not assume the larger model wins.

## Tasks
- [x] Verify the DistilBERTurk model revision and matching tokenizer. Check GPU availability and run a small train/validation pilot before full training.
- [x] Implement one reusable Transformer training CLI for both models. Read existing CSVs, use exact numeric label_to_id mapping and inverse id2label, tokenize using the model's tokenizer, apply padding/truncation and attention masks. Choose max length from train length distribution and record truncation.
- [x] Fine-tune DistilBERTurk with a 60-class classification head on train. Select the best checkpoint by validation Macro-F1 over 60 labels and record the configuration.
- [ ] Fine-tune BERTurk using the same splits and evaluator, with comparable tuning budget. Compare per-class F1/confusion matrices with the smaller encoder.
- [ ] Run a small validation-only learning-rate/batch-size sweep; if resources permit repeat the chosen configuration with multiple seeds (target three). Record parameters, checkpoint size, training time, learning curves and resource constraints.
- [ ] Save checkpoint and tokenizer together. Verify independent reload and arbitrary unlabeled text inference, including OOD inputs. Export one ID prediction per sample, maximum softmax confidence and optional ordered logits. Final test only after freeze.

## Implementation files
- src/models/train_transformer.py — shared fine-tuning entry point and validation prediction export.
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

## Handoff and acceptance
Member 3 receives tokenizer/checkpoint loading instructions, confidence and optional logits in label ID order. Member 4 receives exact model revisions, checkpoint locations, parameter counts, size, training time, settings, prediction files and benchmark adapter. Done when both encoders have runnable training and independent inference, saved tokenizer/checkpoint, validation metrics, training curves, shared evaluator results, frozen configuration and final test results. If GPU access prevents training, record the blocker and pilot evidence.

## Additional target after core delivery
If time permits, coordinate with Member 1/3/4 on teacher-student distillation and ONNX/INT8. Choose teacher by validation performance, freeze it, cache train-only logits, compare standard vs distilled student at equal training budget. For INT8, verify FP32 ONNX parity before quantization and reselect OOD thresholds on validation. Do not let these targets delay core delivery.
