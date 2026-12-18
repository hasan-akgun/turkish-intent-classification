# What the baselines learned on Turkish MASSIVE

Across 11 runs with seed 42, character TF-IDF with logistic regression achieved the highest validation Macro-F1. TextCNN ranked second on Macro-F1, while BiLSTM classified more individual utterances correctly. Accuracy counts each utterance equally. Our selection metric gives each of the 60 intent classes equal weight. The official validation split contains 2,033 utterances across 59 observed classes.

| Selected model | Correct | Macro-F1 (60) | Accuracy | Mean confidence | Calibration error (pp) |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 1,683 | 79.65% | 82.78% | 71.57% | 11.22 |
| TextCNN | 1,532 | 71.99% | 75.36% | 85.51% | 10.22 |
| BiLSTM | 1,552 | 71.23% | 76.34% | 82.70% | 6.36 |

## Character features helped with unfamiliar words

On the 954 utterances containing a token outside the neural vocabulary, TF-IDF achieved 74.74% accuracy, TextCNN 63.52% and BiLSTM 64.88%. On the 1,079 remaining utterances, their accuracies were 89.90%, 85.82% and 86.47%. In the logistic regression experiments at fixed C=1, switching from whole-word unigrams to character sequences of length 3–5 improved accuracy on the unfamiliar-token group from 64.78% to 72.54%.

For “bana bir hayvan fıkrası anlatır mısın” (`validation_638`), both neural models mapped “fıkrası” to their unknown token and predicted `general_quirky`. The character model predicted `general_joke`. In its linear classifier, the features “fıkra” and “fıkr” each contributed about +0.457 to the score difference in favor of the joke intent. This explains part of this prediction. Other differences between the architectures and training settings also affect the overall comparison.

## Shared errors and repeated texts

All three models missed 247 utterances and chose the same incorrect intent on 113 of them. For “odayı daha karanlık yap” (`validation_24`), all three predicted increasing the light intensity when the user requested dimming.

Exact training-text matches account for 123 validation rows. On the other 1,910 rows, Macro-F1 reached 78.52% for TF-IDF, 70.27% for TextCNN and 69.91% for BiLSTM. The ranking held. One shared error illustrates conflicting labels across splits. The identical text “gün batımı ne zaman” (`validation_4822`) has the training label `datetime_query` and the validation label `qa_factoid`. All three predicted the training label.

## Confidence and observed correctness

For each model we grouped top-label confidence into ten equal-width bins. Expected calibration error (ECE) averages the absolute gap between mean confidence and accuracy in each bin, weighted by its sample count. BiLSTM had the lowest ECE across 5, 10, 15 and 20 bins.

| Predictions with confidence ≥90% | Rows | Errors | Accuracy within group |
|---|---:|---:|---:|
| TF-IDF | 762 | 11 | 98.56% |
| TextCNN | 1,366 | 99 | 92.75% |
| BiLSTM | 1,225 | 69 | 94.37% |

For “cumartesi programımdan market alışverişini sil” (`validation_7738`), TF-IDF and TextCNN both predicted list removal. The annotated intent is calendar removal. They assigned 26.37% and 99.97% confidence to the same incorrect label. These validation measurements describe supported intents. Evaluating rejection of unsupported requests requires the team's OOD data.

The [experiment table](experiments.csv) records each run. To check the confidence results, join the selected runs' validation prediction CSVs from the checkpoint package to the official validation rows by `sample_id`. Count matches between `predicted_label` and `label` within each confidence group.

## Reproduce these findings

Run from the repository root with the project environment and selected model package available.

```bash
python -m src.analysis.baseline_confidence
python -m src.analysis.baseline_errors
```

The error analysis also needs the original `tfidf_word1_c1_seed42` and `tfidf_charwb35_c1_seed42` predictions and evaluator reports. These can be reproduced with the two corresponding commands in [experiments.csv](experiments.csv). The scripts write detailed CSVs and figures to `outputs/comparison/confidence_seed42_reproduced/` and `outputs/comparison/selected_seed42_reproduced/`.

![Vocabulary and duplicate sensitivity](figures/validation_diagnostics.png)

![Confidence reliability diagram](figures/reliability.png)
