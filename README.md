# Turkish Intent Classification

An NLP and deep learning course project comparing lightweight Turkish intent classifiers with larger language models. We use the **Turkish subset of [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive)** (60 intent classes) and investigate classification accuracy, out-of-distribution (OOD) detection, latency, and resource usage.

## Requirements

- Python **3.13** (developed with 3.13.1)
- Git
- Internet access for the first dataset download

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

5. Prepare the dataset:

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
src/evaluation/        Shared evaluation code
src/models/            Train-from-scratch neural baselines
data/raw/              Locally cached dataset
data/processed/        Prepared CSV splits
outputs/               Analysis and model results
requirements.txt       Python dependencies
```

## Evaluation

`src/evaluation/evaluate.py` compares prediction CSVs against a selected split using `sample_id`. Each prediction file must contain **`sample_id`** and **`predicted_label`** columns and exactly one prediction per example.

```bash
python src/evaluation/evaluate.py --split validation --predictions outputs/predictions/tfidf_validation.csv --model-name tfidf
```

Run this command **after** generating the prediction file. It writes accuracy, macro-F1, per-class metrics, and a confusion matrix to `outputs/metrics/<model-name>/`.

## Planned Experiments

TF-IDF + Logistic Regression, TextCNN and BiLSTM baselines, small/strong Turkish transformer encoders, frontier LLM comparison, OOD rejection, followed by quantization, knowledge distillation, and LLM fallback experiments.

**Dataset source:** [Amazon MASSIVE on Hugging Face](https://huggingface.co/datasets/AmazonScience/massive).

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

Select configurations using validation scores. Once the model configurations are fixed, evaluate their saved checkpoints on the untouched test split:

```bash
python -m src.models.train_neural --model textcnn --test-only
python -m src.models.train_neural --model bilstm --test-only
```

For an alternative run, pass its original `--run-name` and matching `--model` with `--test-only`. Do not tune hyperparameters using test results. Compare the final models using the same official split, Macro-F1, accuracy, parameter count and training time. Keep the classical and pretrained Transformer baselines for the NLP comparison. Review the existing cross-split duplicate analysis when interpreting results.

No benchmark scores are claimed until training and evaluation on MASSIVE have been completed. Softmax confidence is recorded for future OOD experiments; it is not itself a validated OOD detector.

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

DistilBERTurk is the default. Pass `--model berturk` to use BERTurk for either a pilot or a full run. Use unique run names. The trainer selects the best checkpoint by validation Macro-F1 across all 60 labels and saves the model and tokenizer under `outputs/transformer/<run-name>/best/`. Full runs export validation predictions and shared metrics. Pilot predictions cover a sampled subset. All runs use train and validation only.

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
