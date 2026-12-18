"""Train a TF-IDF baseline and evaluate it on MASSIVE tr-TR validation."""

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.evaluation.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
LABELS_PATH = ROOT / "configs" / "label_to_id.json"


def build_pipeline(seed, analyzer="word", ngram_range=(1, 1), c=1.0):
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)),
        ("classifier", LogisticRegression(C=c, solver="lbfgs", max_iter=500, random_state=seed)),
    ])


def load_model(path):
    """Load a trusted local checkpoint with its original numeric label mapping."""
    checkpoint = joblib.load(path)
    return checkpoint["pipeline"], checkpoint["label_to_id"]


def predict(pipeline, label_to_id, frame):
    """Predict unlabeled texts in input order and retain the full class probabilities."""
    id_to_label = {index: label for label, index in label_to_id.items()}
    columns = [id_to_label[index] for index in pipeline.classes_]
    probabilities = pd.DataFrame(pipeline.predict_proba(frame["text"]), columns=columns)
    predictions = pd.DataFrame({
        "sample_id": frame["sample_id"].to_numpy(),
        "predicted_label": probabilities.idxmax(axis=1),
        "confidence": probabilities.max(axis=1),
    })
    probabilities.insert(0, "sample_id", predictions["sample_id"])
    return predictions, probabilities


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--analyzer", choices=["word", "char_wb"], default="word")
    parser.add_argument("--ngram-range", type=int, nargs=2, metavar=("MIN", "MAX"), default=(1, 1))
    parser.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("Use letters, digits, underscores and hyphens in the run name.")
    if args.threads < 1:
        parser.error("Thread count must be positive.")
    if not 1 <= args.ngram_range[0] <= args.ngram_range[1]:
        parser.error("Expected 1 <= MIN <= MAX for --ngram-range.")
    if not math.isfinite(args.c) or args.c <= 0:
        parser.error("--c must be positive and finite.")

    run_dir = OUTPUT_DIR / "tfidf" / args.run_name
    predictions_path = OUTPUT_DIR / "predictions" / f"{args.run_name}_validation.csv"
    metrics_dir = OUTPUT_DIR / "metrics" / args.run_name
    if any(path.exists() for path in (run_dir, predictions_path, metrics_dir)):
        parser.error("Outputs already exist. Choose a new run name.")

    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    train_path = DATA_DIR / "train.csv"
    validation_path = DATA_DIR / "validation.csv"
    train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    if set(train["label"]) != set(labels):
        raise ValueError("Training classes do not match label_to_id.json.")
    targets = train["label"].map(labels)
    pipeline = build_pipeline(args.seed, args.analyzer, tuple(args.ngram_range), args.c)
    run_dir.mkdir(parents=True)
    checkpoint_path = run_dir / "model.joblib"

    with threadpool_limits(limits=args.threads):
        # Both the vocabulary and the IDF weights are fitted on train only.
        started = time.perf_counter()
        pipeline.fit(train["text"], targets)
        elapsed = time.perf_counter() - started
        joblib.dump({"pipeline": pipeline, "label_to_id": labels}, checkpoint_path)

        pipeline, labels = load_model(checkpoint_path)
        validation = pd.read_csv(validation_path, dtype=str, keep_default_na=False)
        predictions, probabilities = predict(pipeline, labels, validation)

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    probabilities.to_csv(run_dir / "validation_probabilities.csv", index=False)
    evaluate("validation", predictions_path, args.run_name)
    metrics = json.loads((metrics_dir / "validation_metrics.json").read_text(encoding="utf-8"))

    classifier = pipeline["classifier"]
    vectorizer = pipeline["tfidf"]
    summary = {
        "command": "python -m src.models.train_tfidf " + " ".join(sys.argv[1:]),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "trainer_sha256": sha256(Path(__file__)),
        "dataset": "MASSIVE tr-TR",
        "train_samples": len(train),
        "input_sha256": {p.name: sha256(p) for p in (train_path, validation_path, LABELS_PATH)},
        "config": vars(args),
        "tfidf": {**vectorizer.get_params(), "dtype": vectorizer.dtype.__name__},
        "classifier": classifier.get_params(),
        "iterations": classifier.n_iter_.tolist(),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "classifier_parameters": classifier.coef_.size + classifier.intercept_.size,
        "precision": str(classifier.coef_.dtype),
        "device": "cpu",
        "processor": platform.processor(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "numpy", "scipy", "scikit-learn", "pandas", "joblib", "threadpoolctl"
        )},
        "training_seconds": elapsed,
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": sha256(checkpoint_path),
        "validation": metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Pipeline fit: {elapsed:.2f} seconds. Results: {run_dir}")


if __name__ == "__main__":
    main()
