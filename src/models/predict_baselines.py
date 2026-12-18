"""Run Member 1's selected models on unlabeled texts or UTF-8 CSV files."""

import argparse
import csv
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "tfidf": ROOT / "outputs/tfidf/tfidf_charwb35_c5_seed42/model.joblib",
    "textcnn": ROOT / "outputs/neural/textcnn_lr002_seed42/best.pt",
    "bilstm": ROOT / "outputs/neural/bilstm_lr002_seed42/best.pt",
}


@dataclass
class Baseline:
    version: str
    labels: list[str]
    predict_proba: Callable[[list[str]], np.ndarray]


def load_model(name, *, device="cpu", checkpoint=None):
    """Load a trusted checkpoint once. The returned model can serve multiple batches."""
    if name not in CHECKPOINTS:
        raise ValueError(f"Unknown baseline: {name}")
    if device not in ("cpu", "cuda") or (name == "tfidf" and device != "cpu"):
        raise ValueError(f"Unsupported device for {name}: {device}")
    path = CHECKPOINTS[name] if checkpoint is None else Path(checkpoint)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    summary = path.with_name("summary.json")
    if summary.is_file():
        metadata = json.loads(summary.read_text(encoding="utf-8"))
        if metadata.get("checkpoint_sha256", digest) != digest:
            raise ValueError("Checkpoint checksum does not match summary.json.")

    labels = json.loads((ROOT / "configs/label_to_id.json").read_text(encoding="utf-8"))
    ordered = sorted(labels, key=labels.get)
    if name == "tfidf":
        from src.models.train_tfidf import load_model as load_tfidf

        pipeline, saved_labels = load_tfidf(path)
        if saved_labels != labels or list(pipeline.classes_) != [labels[k] for k in ordered]:
            raise ValueError("TF-IDF classes do not match label_to_id.json.")
        score = pipeline.predict_proba
    else:
        import torch
        from src.models.train_neural import build_model, encode_texts

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["model"] != name or saved["labels"] != labels:
            raise ValueError("Checkpoint architecture or labels do not match.")
        vocab, max_length = saved["vocab"], saved["max_length"]
        network = build_model(name, vocab, labels, saved["dropout"])
        network.load_state_dict(saved["state_dict"])
        network.to(device).eval()

        @torch.inference_mode()
        def score(texts):
            ids, lengths = encode_texts(texts, vocab, max_length)
            return network(ids.to(device), lengths).softmax(dim=1).cpu().numpy()

    return Baseline(f"{name}:{digest}", ordered, score)


def predict_batch(model, texts, sample_ids=None, *, batch_size=64):
    """Keep input order and raw class predictions. Leave thresholding to OOD evaluation."""
    if isinstance(texts, str) or isinstance(sample_ids, str):
        raise TypeError("Use sequences for batch inputs or call predict for one text.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    texts = list(texts)
    ids = list(sample_ids) if sample_ids is not None else [str(i) for i in range(len(texts))]
    if len(ids) != len(texts) or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Provide one nonempty string ID per text.")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs.")

    records = [
        dict(sample_id=i, predicted_label=None, confidence=None, ood_score=None,
             accepted=None, model_version=model.version, status="invalid")
        for i in ids
    ]
    valid = [i for i, text in enumerate(texts) if isinstance(text, str) and text.strip()]
    for start in range(0, len(valid), batch_size):
        indices = valid[start:start + batch_size]
        probabilities = model.predict_proba([texts[i] for i in indices])
        for i, row in zip(indices, probabilities, strict=True):
            if not np.isfinite(row).all():
                records[i]["status"] = "error"
                continue
            top = int(row.argmax())
            confidence = float(row[top])
            records[i].update(predicted_label=model.labels[top], confidence=confidence,
                              ood_score=1 - confidence, status="ok")
    return records


def predict(model, text, sample_id="0"):
    return predict_batch(model, [text], [sample_id])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=CHECKPOINTS)
    parser.add_argument("--checkpoint", type=Path, help="Override the default with a trusted local file.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input", type=Path, help="CSV containing sample_id and text.")
    parser.add_argument("--output", type=Path, help="New prediction CSV for --input.")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Use --input and --output together.")
    if args.output and args.output.exists():
        parser.error("Output already exists. Choose a new file.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    model = load_model(args.model, device=args.device, checkpoint=args.checkpoint)
    if args.text is not None:
        print(json.dumps(predict(model, args.text)))
        return

    with args.input.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"sample_id", "text"}.issubset(reader.fieldnames or []):
            parser.error("Input CSV requires sample_id and text columns.")
        rows = list(reader)
    if not rows:
        parser.error("Input CSV contains no samples.")
    records = predict_batch(model, [r["text"] for r in rows], [r["sample_id"] for r in rows],
                            batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
