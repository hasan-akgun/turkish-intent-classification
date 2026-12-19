"""Run offline inference with a saved DistilBERTurk or BERTurk training run."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABEL_MAP = Path(__file__).resolve().parents[2] / "configs" / "label_to_id.json"


class TransformerPredictor:
    """Load a trainer run once and score batches of unlabeled Turkish text."""

    def __init__(self, run_dir, device="cpu"):
        run_dir = Path(run_dir)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.max_length = summary["max_length"]
        self.model_version = summary["config"]["run_name"]
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(run_dir / "best", local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            run_dir / "best", local_files_only=True
        )
        label_to_id = json.loads(LABEL_MAP.read_text(encoding="utf-8"))
        id_to_label = {index: label for label, index in label_to_id.items()}
        if self.model.config.id2label != id_to_label:
            raise ValueError("Checkpoint labels do not match the shared numeric label mapping.")
        self.labels = [id_to_label[index] for index in range(len(id_to_label))]
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame, batch_size=16, include_logits=False):
        """Return one prediction per input row, preserving order and sample IDs."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if not {"sample_id", "text"}.issubset(frame.columns):
            raise ValueError("Input must contain sample_id and text columns.")
        sample_ids = frame["sample_id"]
        if sample_ids.isna().any() or sample_ids.eq("").any() or sample_ids.duplicated().any():
            raise ValueError("Input sample IDs must be nonempty and unique.")

        texts = frame["text"].tolist()
        predictions, confidences, logits_rows = [], [], []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**batch).logits
            confidence, prediction = logits.softmax(dim=1).max(dim=1)
            predictions.extend(self.labels[index] for index in prediction.tolist())
            confidences.extend(confidence.tolist())
            if include_logits:
                logits_rows.extend(logits.tolist())

        result = pd.DataFrame({
            "sample_id": sample_ids.tolist(),
            "predicted_label": predictions,
            "confidence": confidences,
            "model_version": self.model_version,
            "status": "ok",
        })
        if include_logits:
            logits_frame = pd.DataFrame(logits_rows, columns=[f"logit_{label}" for label in self.labels])
            result = pd.concat([result, logits_frame], axis=1)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Trainer output directory containing best/ and summary.json.")
    parser.add_argument("--input", required=True, type=Path, help="UTF-8 CSV with sample_id and text columns.")
    parser.add_argument("--output", required=True, type=Path, help="New prediction CSV path.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--include-logits", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and thread count must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.output.exists():
        parser.error("Output already exists; choose a new path.")

    torch.set_num_threads(args.threads)
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding="utf-8")
    predictor = TransformerPredictor(args.run_dir, device=args.device)
    predictions = predictor.predict(frame, batch_size=args.batch_size, include_logits=args.include_logits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, mode="x", encoding="utf-8")
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
