# Member 1 — Classical ML and neural baselines

Branch: feature/classical-neural-baselines. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Tasks
- [ ] Implement TF-IDF + Logistic Regression using a scikit-learn Pipeline. Fit only on train. Compare word and character n-grams and a small set of C values using validation macro_f1_60. Save the fitted pipeline and export predictions/probabilities.
- [ ] Run existing TextCNN with defaults first: 64-dimensional embeddings, Conv1D kernels 3/5/7, masked global max pooling, dropout, 60-way linear head.
- [ ] Run existing BiLSTM under the same protocol: 64-dimensional embeddings, 64 hidden units per direction, packed sequences, dropout, 60-way head. Select best checkpoint by validation macro_f1_60.
- [ ] Try a limited learning-rate or dropout ablation with unique run names; change one factor at a time. Record seed, parameter count, model size, training time and hardware.
- [ ] Plot train/validation loss, accuracy and Macro-F1; inspect per-class F1 and confusion matrices.
- [ ] Provide model loading and arbitrary-text inference adapters (the existing neural make_loader requires labels, so unlabeled OOD inference needs an adapter). Export confidence and optional ordered logits. Run final test only after freeze.

## Files
Proposed: src/models/train_tfidf.py, src/visualization/training_curves.py. Existing: src/models/train_neural.py. Avoid changing shared evaluator or other members' files without coordination.

## Existing commands
```bash
python -m pip install -r requirements-deep-learning.txt
python -m src.models.train_neural --model textcnn
python -m src.models.train_neural --model bilstm
python -m src.models.train_neural --model textcnn --dropout 0 --run-name textcnn_no_dropout
```
After freeze: use --test-only with the original --model and --run-name for the chosen checkpoint. CPU is default; optional --device cuda. Use a small smoke test before full runs.

## Handoff and acceptance
Member 3 needs loaders, confidence and optionally logits for ID/OOD. Member 4 needs checkpoint access, prediction CSVs, parameter counts, size, timing and commands. Done when TF-IDF code, all three model results, neural best.pt/history.csv/summary.json, learning curves, evaluator reports and reproducible inference are available. Document blockers instead of marking unfinished work done.
