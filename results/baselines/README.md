# Baseline validation results

We selected one run per model by the highest validation `macro_f1_60` across 11 experiments with seed 42. All models trained on the official 11,514 training rows of MASSIVE tr-TR. The [shared evaluator](../../src/evaluation/evaluate.py) scored all 2,033 validation rows. The team must freeze configurations before final test evaluation.

| Selected run | Accuracy | Macro-F1 (60) | Macro-F1 (present) | Best epoch |
|---|---:|---:|---:|---:|
| [tfidf_charwb35_c5_seed42](tfidf/summary.json) | 0.8278 | 0.7965 | 0.8100 | n/a |
| [textcnn_lr002_seed42](textcnn/summary.json) | 0.7536 | 0.7199 | 0.7321 | 12 |
| [bilstm_lr002_seed42](bilstm/summary.json) | 0.7634 | 0.7123 | 0.7244 | 11 |

The validation split contains 59 labels. The absent label `audio_volume_other` contributes zero to the 60-label average. We retained the official split, including 123 rows with an exact text match in train. These single-seed results do not measure OOD rejection or inference speed.

## Reproduce the comparison

- [All commands, settings and metrics](experiments.csv) and [per-class scores](per_class_f1.csv) accompany the [TF-IDF comparison](figures/tfidf_validation.png) and [neural comparison](figures/neural_validation.png).
- Each selected run links to its original summary. TF-IDF duration covers the CPU pipeline fit. Neural durations include GPU training, epoch validation and checkpoint writes.
- See [TextCNN history](textcnn/history.csv) and [curves](textcnn/training_curves.png), plus [BiLSTM history](bilstm/history.csv) and [curves](bilstm/training_curves.png). To regenerate a plot, run `python -m src.visualization.training_curves outputs/neural/<run-name>` from the repository root.
- Follow the [baseline workstream](../../docs/workstreams/01-baselines.md) for setup and use a fresh run name for repeats. The recorded `git_head` identifies the base commit at training time. The trainers included uncommitted changes. The summaries preserve the original file hashes. The neural trainer later exposed its text encoding helper for inference.

## Checkpoint handoff for Members 3 and 4

Member 1 prepared `baselines_seed42.zip` (19,337,219 bytes, 26 files) for separate transfer through team storage. Access is pending. Git contains only compact reports and plots in this directory.

1. Obtain the archive from Member 1. Before loading any model, run `Get-FileHash .\baselines_seed42.zip -Algorithm SHA256` in PowerShell and compare with `3af9171a0fc75cc62a0718624ccb5ce9b45f2bfeeb6b9ba47852449313d07dea`.
2. Extract the trusted archive at a clean repository root. It provides the `outputs/` directory. Avoid overwriting existing runs. Keep each checkpoint with its accompanying `summary.json`.
3. In the project environment, run the commands below from the repository root. Expect three passing tests with no skips. The validation check requires the three checkpoints and matching reference CSVs. It compares each predicted label and confidence with the saved values.

```bash
python -m unittest discover -s tests -p test_predict_baselines.py -v
python -m src.models.predict_baselines --model textcnn --text "yarın sabah saat sekizde beni uyandır"
```

The archive includes evaluator inputs in `outputs/predictions/`, reports in `outputs/metrics/` and scored rows in `outputs/inference/`. Use `sample_id` to join records. Member 3 selects the threshold separately using validation data. Member 4 can use the [batch API](../../docs/workstreams/01-baselines.md#inference-for-members-3-and-4) to measure latency after loading each model.
