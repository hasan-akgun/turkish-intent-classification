
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs" / "metrics"

with open(ROOT / "configs" / "label_to_id.json", encoding="utf-8") as file:
    ALL_LABELS = list(json.load(file).keys())


def calculate_metrics(y_true, y_pred):
    unknown_labels = (set(y_true) | set(y_pred)) - set(ALL_LABELS)

    if unknown_labels:
        raise ValueError(f"Bilinmeyen intent etiketleri: {sorted(unknown_labels)}")

    present_labels = [label for label in ALL_LABELS if label in set(y_true)]

    metrics = {
        "samples": len(y_true),
        "present_classes": len(present_labels),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1_present": f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0),
        "macro_f1_60": f1_score(y_true, y_pred, labels=ALL_LABELS, average="macro", zero_division=0)
    }

    report = classification_report(
        y_true, y_pred,
        labels=ALL_LABELS,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(y_true, y_pred, labels=ALL_LABELS)

    return metrics, report, matrix


def evaluate(split_name, predictions_path, model_name):
    true_path = DATA_DIR / f"{split_name}.csv"

    actual = pd.read_csv(true_path, dtype=str, keep_default_na=False)
    predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)

    required = {"sample_id", "predicted_label"}

    if not required.issubset(predictions.columns):
        raise ValueError(f"Eksik tahmin sütunları: {required - set(predictions.columns)}")

    if actual["sample_id"].duplicated().any() or predictions["sample_id"].duplicated().any():
        raise ValueError("Tekrarlanan sample_id bulundu.")

    actual_ids = set(actual["sample_id"])
    predicted_ids = set(predictions["sample_id"])

    if actual_ids != predicted_ids:
        raise ValueError(
            f"Eksik tahmin: {len(actual_ids - predicted_ids)}, "
            f"fazladan tahmin: {len(predicted_ids - actual_ids)}"
        )

    merged = actual[["sample_id", "label"]].merge(
        predictions[["sample_id", "predicted_label"]],
        on="sample_id",
        validate="one_to_one",
        sort=False
    )

    metrics, report, matrix = calculate_metrics(
        merged["label"].tolist(),
        merged["predicted_label"].tolist()
    )

    output_path = OUTPUT_DIR / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / f"{split_name}_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    class_report = pd.DataFrame(report).transpose()
    class_report.to_csv(output_path / f"{split_name}_class_report.csv", encoding="utf-8")

    matrix_df = pd.DataFrame(matrix, index=ALL_LABELS, columns=ALL_LABELS)
    matrix_df.to_csv(output_path / f"{split_name}_confusion_matrix.csv", encoding="utf-8")

    print(f"\nModel: {model_name}")
    print(f"Split: {split_name}")
    print(f"Örnek sayısı: {metrics['samples']}")
    print(f"Temsil edilen sınıf: {metrics['present_classes']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1 (present): {metrics['macro_f1_present']:.4f}")
    print(f"Macro-F1 (60): {metrics['macro_f1_60']:.4f}")
    print(f"\nSonuçlar kaydedildi: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--model-name", required=True)

    args = parser.parse_args()
    evaluate(args.split, args.predictions, args.model_name)
