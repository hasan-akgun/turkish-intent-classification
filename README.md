# Turkish Intent Classification

An NLP and deep learning course project comparing five local classifiers with a frontier LLM on 60 Turkish intent classes. The evaluation uses the official Turkish splits of Amazon MASSIVE, a reviewed near/far out-of-distribution (OOD) set, and separate validation workloads for latency benchmarking. [Amazon MASSIVE on Hugging Face](https://huggingface.co/datasets/AmazonScience/massive)

## Final submission

- [Final report](docs/FINAL_REPORT.md)
- [Final comparison table](results/final_test/final_comparison.md) · [Full-precision CSV](results/final_test/final_comparison.csv)
- [Frontier LLM batch-50 validation benchmark](results/llm_benchmark/runs/frontier_codex_validation_500_bs50_c1/benchmark.json) · [Matched batch-1 validation benchmark](results/llm_benchmark/runs/matched_validation_batch1_16/benchmark.json)

The completed experiments cover TF-IDF with logistic regression, TextCNN, BiLSTM, DistilBERTurk, BERTurk, and Codex `gpt-6.3-astra` in ID-only and `UNKNOWN`-enabled modes. The ID-only Codex run reached **89.54% test accuracy**. BERTurk led the local models at **86.62%** and had the lowest local OOD false acceptance rate at **34.3%**. The report records the original `UNKNOWN`-enabled run and its 224-case follow-up, and keeps validation latency separate from held-out quality scores.

Review the saved results directly from this checkout. To regenerate the comparison tables from tracked summaries, run `python -m src.benchmark.final_tables` from the repository root.

For reproducing model runs, use the checkpoint hashes, external artifact locations and run instructions in the handoffs. [Baseline handoff](results/baselines/README.md#checkpoint-handoff-for-members-3-and-4) · [Transformer handoff](results/transformers/HANDOFF.md)

## Requirements

- Python **3.13** (developed with 3.13.1)
- Git
- Internet access for optional dataset regeneration and pretrained model downloads

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/hasan-akgun/turkish-intent-classification.git
   cd turkish-intent-classification
   ```


2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it:

   **Windows (PowerShell):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. The official processed CSVs and label mapping are included. To regenerate them from the source dataset, run the preparation script.

   ```bash
   python src/data/prepare_massive.py
   ```

   This downloads MASSIVE `tr-TR`, saves the original dataset under `data/raw/massive_tr/`, and generates `data/processed/{train,validation,test}.csv` and `configs/label_to_id.json`. Keep the official splits unchanged.

6. Run the data analysis:

   ```bash
   python src/data/analyze_massive.py
   python src/data/inspect_issues.py
   ```

   Reports are written to `outputs/data_analysis/`.

## Dataset

| Split | Samples |
| --- | ---: |
| Train | 11,514 |
| Validation | 2,033 |
| Test | 2,974 |

The dataset contains **60 intent labels**. Use **train** for fitting, **validation** for model/threshold selection, and **test** only for final evaluation. Some utterances repeat across splits; see the analysis reports before interpreting results.

## Project Structure

```text
configs/               Intent-to-ID mapping
src/data/              Dataset preparation and analysis
src/evaluation/        Shared closed-set evaluation code
src/models/            Classical, neural and Transformer models
src/ood/               OOD dataset preparation, scoring and evaluation
src/llm/               LLM prompts and scoring
src/benchmark/         Local inference benchmarking and results aggregation
data/raw/              Locally cached dataset
data/processed/        Prepared CSV splits
data/ood/              Reviewed near/far OOD splits
docs/FINAL_REPORT.md   Final experiments, results and limitations
results/               Tracked summaries, manifests and comparison tables
outputs/               Analysis and model results
requirements.txt       Python dependencies
```

## Evaluation

`src/evaluation/evaluate.py` compares prediction CSVs against a selected split using `sample_id`. Each prediction file must contain **`sample_id`** and **`predicted_label`** columns and exactly one prediction per example.

```bash
python src/evaluation/evaluate.py --split validation --predictions outputs/predictions/tfidf_validation.csv --model-name tfidf
```

Run this command **after** generating the prediction file. It writes accuracy, macro-F1, per-class metrics, and a confusion matrix to `outputs/metrics/<model-name>/`.

## Deep Learning Baselines

Two small PyTorch models are trained **from scratch** on the existing MASSIVE Turkish train split:

- **TextCNN:** trainable 64-dimensional word embeddings, parallel 1D convolutions (kernel sizes 3, 5, and 7), ReLU, masked global max pooling, dropout and a 60-class linear head.
- **BiLSTM:** trainable 64-dimensional word embeddings, bidirectional LSTM with 64 hidden units per direction, dropout and a 60-class linear head. Packed sequences exclude padding from recurrence.

The vocabulary is built only from the training split. Both architectures use identical tokenization, cross-entropy loss, AdamW, gradient clipping, validation Macro-F1 checkpoint selection and early stopping. Official data splits and the shared evaluation script remain unchanged.

Install the additional dependency in the existing virtual environment:

```bash
python -m pip install -r requirements-deep-learning.txt
```

From the repository root, train the two models on CPU (CUDA is optional via `--device cuda`):

```bash
python -m src.models.train_neural --model textcnn
python -m src.models.train_neural --model bilstm
```

Each training run saves:

- `outputs/neural/<run-name>/best.pt`: best checkpoint, vocabulary and label mapping.
- `outputs/neural/<run-name>/history.csv`: epoch-level train/validation loss, accuracy and Macro-F1 for learning curves.
- `outputs/neural/<run-name>/summary.json`: hyperparameters, parameter count, training time and best validation score.
- `outputs/predictions/<run-name>_validation.csv`: sample ID, predicted intent and maximum softmax confidence.
- `outputs/metrics/<run-name>/`: shared evaluation reports and confusion matrix.

Default run names are `textcnn` and `bilstm`. Use a unique `--run-name` for each additional experiment to avoid overwriting its outputs. For example, a simple regularization ablation:

```bash
python -m src.models.train_neural --model textcnn --dropout 0 --run-name textcnn_no_dropout
python -m src.models.train_neural --model bilstm --dropout 0 --run-name bilstm_no_dropout
```

The project selected the final configurations on validation. The baseline results record the TF-IDF, TextCNN and BiLSTM experiments, frozen checkpoints and completed test runs. [Baseline results](results/baselines/README.md) · [Baseline test record](results/baselines/final_test/README.md)

## Turkish Transformers (DistilBERTurk and BERTurk)

After preparing MASSIVE, install the transformer dependencies and run a short pilot:

```bash
python -m pip install -r requirements-transformer.txt
python -m src.models.train_transformer --pilot --run-name distilberturk_pilot
python -m src.models.train_transformer --model berturk --pilot --run-name berturk_pilot --device cuda
```

After a successful pilot, run full training on CPU:

```bash
python -m src.models.train_transformer --run-name distilberturk_seed42
```

DistilBERTurk is the default. Pass `--model berturk` to use BERTurk for either a pilot or a full training run. Use unique run names. The trainer uses the train and validation splits, selects the best checkpoint by validation Macro-F1 across all 60 labels and saves the model and tokenizer under `outputs/transformer/<run-name>/best/`. Full training runs export validation predictions and shared metrics. Pilot predictions cover a sampled subset. The separate test record documents the completed evaluation of both frozen checkpoints. [Transformer test record](results/transformers/final_test_results.json)

### Reproduce the Windows CUDA validation run

The reported run used Python 3.13.1 on Windows, PyTorch `2.11.0+cu128`, and Transformers `5.24.1`. From the repository root, use the project `.venv`. If it does not exist, create it with `py -3.13 -m venv .venv` using Python 3.13.1.

```powershell
.\.venv\Scripts\python.exe -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-transformer.txt 'transformers==5.24.1'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
```

```powershell
$env:HF_HOME = Join-Path $PWD.Path '.venv\huggingface'
.\.venv\Scripts\python.exe -m src.models.train_transformer --run-name distilberturk_full_seed42_bs16 --device cuda --epochs 3 --batch-size 16 --learning-rate 2e-5 --seed 42
```

With an empty cache, leave `HF_HUB_OFFLINE` unset so the trainer can download the pinned model and tokenizer. Once they are cached, set `$env:HF_HUB_OFFLINE = '1'` to run offline. The trainer uses four CPU threads by default.
