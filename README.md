# Turkish Intent Classification

An NLP course project comparing lightweight Turkish intent classifiers with larger language models. We use the **Turkish subset of [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive)** (60 intent classes) and investigate classification accuracy, out-of-distribution (OOD) detection, latency, and resource usage.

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

TF-IDF + Logistic Regression, small/strong Turkish transformer encoders, frontier LLM comparison, OOD rejection, followed by quantization, knowledge distillation, and LLM fallback experiments.

**Dataset source:** [Amazon MASSIVE on Hugging Face](https://huggingface.co/datasets/AmazonScience/massive).
