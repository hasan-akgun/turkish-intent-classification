import argparse
import hashlib
import json
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
PAD, UNK = 0, 1


def tokenize(text):
    text = text.translate(str.maketrans({"I": "ı", "İ": "i"})).lower()
    return re.findall(r"\w+|[^\w\s]", text)


def build_vocab(texts, min_freq):
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for token, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])):
        if count >= min_freq:
            vocab[token] = len(vocab)
    return vocab


def load_split(split):
    return pd.read_csv(DATA_DIR / f"{split}.csv", dtype=str, keep_default_na=False)


def encode_texts(texts, vocab, max_length):
    """Use identical tokenization, truncation and padding for training and inference."""
    sequences, lengths = [], []
    for text in texts:
        ids = [vocab.get(token, UNK) for token in tokenize(text)[:max_length]] or [UNK]
        lengths.append(len(ids))
        sequences.append(ids + [PAD] * (max_length - len(ids)))
    return torch.tensor(sequences, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def make_loader(frame, vocab, labels, max_length, batch_size, shuffle=False, seed=42):
    sequences, lengths = encode_texts(frame["text"], vocab, max_length)
    targets = [labels[label] for label in frame["label"]]
    dataset = TensorDataset(sequences, lengths, torch.tensor(targets, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed))


class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(64, 64, kernel_size=k, padding=k // 2) for k in (3, 5, 7))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, ids, lengths):
        embedded = self.embedding(ids).transpose(1, 2)
        mask = ids.ne(PAD).unsqueeze(1)
        features = [conv(embedded).relu().masked_fill(~mask, float("-inf")).amax(dim=2) for conv in self.convs]
        return self.classifier(self.dropout(torch.cat(features, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, num_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=PAD)
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))


def build_model(name, vocab, labels, dropout):
    model_class = {"textcnn": TextCNN, "bilstm": BiLSTM}[name]
    return model_class(len(vocab), len(labels), dropout)


def run_epoch(model, loader, device, num_classes, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, targets, predictions, confidences = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for ids, lengths, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(labels)
            confidence, prediction = logits.detach().softmax(dim=1).max(dim=1)
            targets.extend(labels.cpu().tolist())
            predictions.extend(prediction.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())
    metrics = {"loss": total_loss / len(targets), "accuracy": sum(a == b for a, b in zip(targets, predictions)) / len(targets),
               "macro_f1_60": f1_score(targets, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)}
    return metrics, predictions, confidences


def export_predictions(model, frame, vocab, labels, max_length, args, device, split, run_name):
    loader = make_loader(frame, vocab, labels, max_length, args.batch_size)
    metrics, predictions, confidences = run_epoch(model, loader, device, len(labels))
    id_to_label = {index: label for label, index in labels.items()}
    path = OUTPUT_DIR / "predictions" / f"{run_name}_{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": frame["sample_id"], "predicted_label": [id_to_label[index] for index in predictions], "confidence": confidences}).to_csv(path, index=False)
    evaluate(split, path, run_name)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["textcnn", "bilstm"], required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max-length", type=int, default=40)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length, args.min_freq, args.patience, args.threads) < 1 or args.learning_rate <= 0 or not 0 <= args.dropout < 1:
        parser.error("Training parameters must be positive; dropout must be in [0, 1).")
    run_name = args.run_name or args.model
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_name):
        parser.error("Run name may contain only letters, digits, underscores and hyphens.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu.")
    labels = json.loads((ROOT / "configs" / "label_to_id.json").read_text(encoding="utf-8"))
    run_dir = OUTPUT_DIR / "neural" / run_name
    checkpoint_path = run_dir / "best.pt"

    if args.test_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["model"] != args.model or checkpoint["labels"] != labels:
            raise ValueError("Checkpoint architecture or label mapping does not match.")
        model = build_model(args.model, checkpoint["vocab"], labels, checkpoint["dropout"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        export_predictions(model, load_split("test"), checkpoint["vocab"], labels, checkpoint["max_length"], args, device, "test", run_name)
        return

    predictions_path = OUTPUT_DIR / "predictions" / f"{run_name}_validation.csv"
    metrics_dir = OUTPUT_DIR / "metrics" / run_name
    if any(path.exists() for path in (run_dir, predictions_path, metrics_dir)):
        parser.error("Outputs already exist. Choose a new run name.")

    train, validation = load_split("train"), load_split("validation")
    vocab = build_vocab(train["text"], args.min_freq)
    train_loader = make_loader(train, vocab, labels, args.max_length, args.batch_size, shuffle=True, seed=args.seed)
    validation_loader = make_loader(validation, vocab, labels, args.max_length, args.batch_size)
    model = build_model(args.model, vocab, labels, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    run_dir.mkdir(parents=True)
    best_f1, best_epoch, history = -1.0, 0, []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_metrics, _, _ = run_epoch(model, train_loader, device, len(labels), optimizer)
        val_metrics, _, _ = run_epoch(model, validation_loader, device, len(labels))
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"validation_{k}": v for k, v in val_metrics.items()}})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, val loss={val_metrics['loss']:.4f}, val macro-F1={val_metrics['macro_f1_60']:.4f}")
        if val_metrics["macro_f1_60"] > best_f1:
            best_f1, best_epoch = val_metrics["macro_f1_60"], epoch
            torch.save({"model": args.model, "state_dict": model.state_dict(), "vocab": vocab, "labels": labels, "max_length": args.max_length, "dropout": args.dropout}, checkpoint_path)
        elif epoch - best_epoch >= args.patience:
            break
    elapsed = time.perf_counter() - started
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    export_predictions(model, validation, vocab, labels, args.max_length, args, device, "validation", run_name)
    inputs = [DATA_DIR / "train.csv", DATA_DIR / "validation.csv", ROOT / "configs" / "label_to_id.json"]
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_head = None
    summary = {
        "config": {**vars(args), "run_name": run_name},
        "command": "python -m src.models.train_neural " + " ".join(sys.argv[1:]),
        "git_head": git_head,
        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset": "MASSIVE tr-TR",
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "train_samples": len(train),
        "truncated_samples": {
            split: sum(len(tokenize(text)) > args.max_length for text in frame["text"])
            for split, frame in (("train", train), ("validation", validation))
        },
        "parameters": sum(p.numel() for p in model.parameters()),
        "vocabulary_size": len(vocab),
        "best_epoch": best_epoch,
        "best_validation_macro_f1_60": best_f1,
        "validation": json.loads((metrics_dir / "validation_metrics.json").read_text(encoding="utf-8")),
        "training_seconds": elapsed,
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "precision": str(next(model.parameters()).dtype),
        "processor": platform.processor(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda,
        "python": platform.python_version(),
        "torch_version": str(torch.__version__),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best epoch: {best_epoch}; results: {run_dir}")


if __name__ == "__main__":
    main()
