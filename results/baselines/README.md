# Baseline validation results

We selected one run per model by the highest validation `macro_f1_60` across 11 experiments with seed 42. All models trained on the official 11,514 training rows of MASSIVE tr-TR. The [shared evaluator](../../src/evaluation/evaluate.py) scored all 2,033 validation rows. The [final test report](final_test/README.md) records the subsequent evaluation of the frozen models on 2,974 test rows.

| Selected run | Accuracy | Macro-F1 (60) | Macro-F1 (present) | Best epoch |
|---|---:|---:|---:|---:|
| [tfidf_charwb35_c5_seed42](tfidf/summary.json) | 0.8278 | 0.7965 | 0.8100 | n/a |
| [textcnn_lr002_seed42](textcnn/summary.json) | 0.7536 | 0.7199 | 0.7321 | 12 |
| [bilstm_lr002_seed42](bilstm/summary.json) | 0.7634 | 0.7123 | 0.7244 | 11 |

The validation split contains 59 labels. The absent label `audio_volume_other` contributes zero to the 60-label average. We retained the official split, including 123 rows with an exact text match in train. These single-seed results do not measure OOD rejection or inference speed.

## Reproduce the comparison

The [validation findings](validation_findings.md) explain the vocabulary, shared errors, duplicate sensitivity and confidence results using individual Turkish examples.

- [All commands, settings and metrics](experiments.csv) and [per-class scores](per_class_f1.csv) accompany the [TF-IDF comparison](figures/tfidf_validation.png) and [neural comparison](figures/neural_validation.png).
- Each selected run links to its original summary. TF-IDF duration covers the CPU pipeline fit. Neural durations include GPU training, epoch validation and checkpoint writes.
- See [TextCNN history](textcnn/history.csv) and [curves](textcnn/training_curves.png), plus [BiLSTM history](bilstm/history.csv) and [curves](bilstm/training_curves.png). To regenerate a plot, run `python -m src.visualization.training_curves outputs/neural/<run-name>` from the repository root.
- Follow the [baseline workstream](../../docs/workstreams/01-baselines.md) for setup and use a fresh run name for repeats. The recorded `git_head` identifies the base commit at training time. The trainers included uncommitted changes. The summaries preserve the original file hashes. The neural trainer later exposed its text encoding helper for inference.

## Checkpoint handoff for Members 3 and 4

The [checkpoint manifest](checkpoint_manifest.json) lists the three selected runs, inference code revision, model file hashes, label mapping and validation prediction paths. The [combined team freeze](https://github.com/hasan-akgun/turkish-intent-classification/blob/938718b2b321aae65d48e6a91bd471c43e9fed62/results/transformers/freeze_manifest.json) confirms these checkpoints.

Member 1 prepared `baselines_seed42.zip` (19,337,219 bytes, 26 files) and reported uploading it to Google Drive. On 2026-12-19, Member 3 reported verifying the archive and reproducing all 2,033 validation labels per model (commit `8c9e7e7` in the OOD branch). Member 4 reported loading all three baselines and running the common benchmark on the real checkpoints (commit `0b09def` in the benchmark branch). Git contains only compact reports and plots in this directory.

1. Obtain the archive from Member 1. Before loading any model, run `Get-FileHash .\baselines_seed42.zip -Algorithm SHA256` in PowerShell and compare with `3af9171a0fc75cc62a0718624ccb5ce9b45f2bfeeb6b9ba47852449313d07dea`.
2. Extract the trusted archive at a clean repository root. It provides the `outputs/` directory. Avoid overwriting existing runs. Keep each checkpoint with its accompanying `summary.json`.
3. In the project environment, run the commands below from the repository root. Expect three passing tests with no skips. The validation check requires the three checkpoints and matching reference CSVs. It compares each predicted label and confidence with the saved values.

```bash
python -m src.models.verify_baseline_manifest
python -m unittest discover -s tests -p test_predict_baselines.py -v
python -m src.models.predict_baselines --model textcnn --text "yarın sabah saat sekizde beni uyandır"
```

The manifest retains the original Windows file checksum (`label_mapping.sha256`) as training provenance. The verification command uses `label_mapping.sha256_lf` to normalize CRLF line endings to LF before hashing. This accepts the identical mapping on Windows, Linux and macOS. Checkpoint and archive hashes still cover exact bytes.

The archive includes evaluator inputs in `outputs/predictions/`, reports in `outputs/metrics/` and scored rows in `outputs/inference/`. Use `sample_id` to join records. Member 3 selects the threshold separately using validation data. Member 4 can use the [batch API](../../docs/workstreams/01-baselines.md#inference-for-members-3-and-4) to measure latency after loading each model.

For the benchmark metadata, TF-IDF uses float64. Its classifier has 2,626,740 fitted coefficients and intercepts (the `classifier_parameters` field in [its summary](tfidf/summary.json)). The neural models use float32. Member 4's benchmark measurements remain the source of latency and memory figures.

## Final ID evaluation after team freeze

Once the team freezes its configurations, confirm the three checkpoint hashes and the shared label mapping against the manifest. Run the following PowerShell commands from the repository root with the project environment active. Use the agreed inference settings. The example uses CPU, batch size 64 and four threads, matching the successful validation rehearsal.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
python -m src.models.verify_baseline_manifest
if ($LASTEXITCODE -ne 0) { throw "Manifest verification failed" }
$manifest = Get-Content results/baselines/checkpoint_manifest.json -Raw | ConvertFrom-Json
$tag = 'baselines_final_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
foreach ($model in $manifest.models) {
    $name = "$($tag)_$($model.model)"
    $predictions = "outputs/predictions/${name}_test.csv"
    python -m src.models.predict_baselines --model $model.model --checkpoint $model.checkpoint --input data/processed/test.csv --output $predictions --device cpu --batch-size 64
    if ($LASTEXITCODE -ne 0) { throw "Prediction failed for $name" }
    python -m src.evaluation.evaluate --split test --predictions $predictions --model-name $name
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $name" }
}
```

Retain the prediction CSVs and the three evaluator reports (metrics, class report and confusion matrix) in each new run directory under `outputs/`. Verify the 2,974 test sample IDs per model and record the exact commands, checkpoint versions, inference settings, and resulting metrics in a compact final report.

The corresponding workflow was rehearsed on validation using unlabeled inputs. All 6,099 labels matched their references and all nine shared evaluator reports were identical. The final workflow was subsequently executed on the full official test split. See [final test results and artifact access](final_test/README.md).
