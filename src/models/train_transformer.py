"""Fine-tune DistilBERTurk or BERTurk on the official MASSIVE Turkish splits.

Install requirements.txt, requirements-deep-learning.txt and transformers.
Run from the repository root: python -m src.models.train_transformer --device cuda
For a short pilot, add --pilot --run-name distilberturk_pilot.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.evaluation.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs"
MODELS = {
    "distilberturk": (
        "dbmdz/distilbert-base-turkish-cased",
        "8ecd4d034c2612d4c5940795b4f2552a9f3543d6",
    ),
    "berturk": (
        "dbmdz/bert-base-turkish-cased",
        "b6e1de16c983e0f2c70664591ea3f22810072608",
    ),
}


def load_split(name):
    return pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv", dtype=str, keep_default_na=False)


def make_loader(frame, tokenizer, labels, max_length, batch_size, shuffle=False, seed=42):
    def collate(rows):
        texts, targets = zip(*rows)
        batch = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        batch["labels"] = torch.tensor(targets, dtype=torch.long)
        return batch

    rows = list(zip(frame["text"], frame["label"].map(labels)))
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=torch.Generator().manual_seed(seed))


def run_epoch(model, loader, device, num_classes, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, targets, predictions, confidences = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            if training:
                optimizer.zero_grad()
            result = model(**batch)
            if training:
                result.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += result.loss.item() * len(batch["labels"])
            confidence, prediction = result.logits.detach().softmax(dim=1).max(dim=1)
            targets.extend(batch["labels"].cpu().tolist())
            predictions.extend(prediction.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())
    metrics = {
        "loss": total_loss / len(targets),
        "accuracy": sum(a == b for a, b in zip(targets, predictions)) / len(targets),
        "macro_f1_60": f1_score(targets, predictions, labels=list(range(num_classes)), average="macro", zero_division=0),
    }
    return metrics, predictions, confidences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="distilberturk", help="Pretrained encoder (default: %(default)s).")
    parser.add_argument("--run-name", help="Unique output name (defaults to the model name for full runs).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pilot", action="store_true", help="One epoch on up to 128 training and 64 validation examples.")
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = args.model
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.learning_rate <= 0:
        parser.error("Training parameters must be positive.")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("Invalid run name.")
    if args.pilot and args.run_name in MODELS:
        parser.error("Use a separate --run-name for a pilot.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    labels = json.loads((ROOT / "configs" / "label_to_id.json").read_text(encoding="utf-8"))
    id_to_label = {index: label for label, index in labels.items()}
    if set(id_to_label) != set(range(60)):
        raise ValueError("Expected the shared 60-class label mapping.")
    run_dir = OUTPUT / "transformer" / args.run_name
    if run_dir.exists():
        parser.error("Run already exists; choose a new --run-name.")

    train, validation = load_split("train"), load_split("validation")
    model_id, model_revision = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    lengths = pd.Series([len(ids) for ids in tokenizer(train["text"].tolist(), truncation=False, verbose=False)["input_ids"]])
    max_length = min(128, max(8, int(lengths.quantile(0.99, interpolation="higher"))))
    truncation_rate = float((lengths > max_length).mean())
    if args.pilot:
        train = train.sample(n=min(128, len(train)), random_state=args.seed)
        validation = validation.sample(n=min(64, len(validation)), random_state=args.seed)
    train_loader = make_loader(train, tokenizer, labels, max_length, args.batch_size, True, args.seed)
    validation_loader = make_loader(validation, tokenizer, labels, max_length, args.batch_size)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=model_revision, num_labels=len(labels), label2id=labels, id2label=id_to_label
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    run_dir.mkdir(parents=True)
    history, best_f1, best_epoch = [], -1.0, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(1, (1 if args.pilot else args.epochs) + 1):
        train_metrics, _, _ = run_epoch(model, train_loader, device, len(labels), optimizer)
        val_metrics, _, _ = run_epoch(model, validation_loader, device, len(labels))
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"validation_{k}": v for k, v in val_metrics.items()}})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"Epoch {epoch}: validation Macro-F1={val_metrics['macro_f1_60']:.4f}")
        if val_metrics["macro_f1_60"] > best_f1:
            best_f1, best_epoch = val_metrics["macro_f1_60"], epoch
            model.save_pretrained(run_dir / "best")
            tokenizer.save_pretrained(run_dir / "best")
    elapsed = time.perf_counter() - started
    peak_cuda = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    parameters = sum(p.numel() for p in model.parameters())
    del optimizer, model
    model = AutoModelForSequenceClassification.from_pretrained(run_dir / "best").to(device)
    _, predictions, confidences = run_epoch(model, validation_loader, device, len(labels))
    path = OUTPUT / "predictions" / f"{args.run_name}_validation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": validation["sample_id"].tolist(), "predicted_label": [id_to_label[index] for index in predictions], "confidence": confidences}).to_csv(path, index=False)
    if not args.pilot:
        evaluate("validation", path, args.run_name)
    summary = {"config": vars(args), "model": model_id, "model_revision": model_revision, "max_length": max_length, "train_truncation_rate": truncation_rate, "train_samples": len(train), "validation_samples": len(validation), "parameters": parameters, "best_epoch": best_epoch, "best_validation_macro_f1_60": best_f1, "training_seconds": elapsed, "peak_cuda_allocated_bytes": peak_cuda, "torch_version": str(torch.__version__), "transformers_version": transformers.__version__}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
