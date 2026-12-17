# Member 2 — Transformer models (Hasan Akgun)

Branch: feature/transformer-models. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Goal
Fine-tune lightweight DistilBERTurk and stronger BERTurk encoders on the same 60-class task. Compare quality, size and efficiency; do not assume the larger model wins.

## Tasks
- [ ] Verify actual pretrained model IDs/revisions and matching tokenizers; choose compatible PyTorch/Transformers versions and record them. Check GPU availability; run a tiny train/validation pilot before full training. Use CPU pilot if GPU unavailable.
- [ ] Implement one reusable Transformer training CLI for both models. Read existing CSVs, use exact numeric label_to_id mapping and inverse id2label, tokenize using the model's tokenizer, apply padding/truncation and attention masks. Choose max length from train length distribution and record truncation.
- [ ] Fine-tune DistilBERTurk with a 60-class classification head on train. Select best checkpoint on validation macro_f1_60. Record maximum length, learning rate, batch size, epochs, seed, optimizer and device.
- [ ] Fine-tune BERTurk using the same splits and evaluator, with comparable tuning budget. Compare per-class F1/confusion matrices with the smaller encoder.
- [ ] Run a small validation-only learning-rate/batch-size sweep; if resources permit repeat the chosen configuration with multiple seeds (target three). Record parameters, checkpoint size, training time, learning curves and resource constraints.
- [ ] Save checkpoint and tokenizer together. Verify independent reload and arbitrary unlabeled text inference, including OOD inputs. Export one ID prediction per sample, maximum softmax confidence and optional ordered logits. Final test only after freeze.

## Proposed files (not yet present at baseline)
- src/models/train_transformer.py — shared fine-tuning and inference entry point.
- configs/transformer_config.json — model identifiers and experiment settings.
- requirements-transformers.txt — verified compatible dependencies, installed after base requirements.
Keep existing neural baselines and shared evaluator intact. Coordinate any common adapter with Members 1, 3 and 4.

## Start
```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-deep-learning.txt
# Once the proposed dependency file exists:
python -m pip install -r requirements-transformers.txt
```
Do not assume a specific model ID or CLI flags for unimplemented code. Document exact working commands after implementation.

## Handoff and acceptance
Member 3 receives tokenizer/checkpoint loading instructions, confidence and optional logits in label ID order. Member 4 receives exact model revisions, checkpoint locations, parameter counts, size, training time, settings, prediction files and benchmark adapter. Done when both encoders have runnable training and independent inference, saved tokenizer/checkpoint, validation metrics, training curves, shared evaluator results, frozen configuration and final test results. If GPU access prevents training, record the blocker and pilot evidence.

## Additional target after core delivery
If time permits, coordinate with Member 1/3/4 on teacher-student distillation and ONNX/INT8. Choose teacher by validation performance, freeze it, cache train-only logits, compare standard vs distilled student at equal training budget. For INT8, verify FP32 ONNX parity before quantization and reselect OOD thresholds on validation. Do not let these targets delay core delivery.
