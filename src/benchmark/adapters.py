"""Benchmark adapters wrapping Member 1 (baselines) and Member 2 (transformers) inference code.

Use with:  python -m src.benchmark.benchmark_models --adapter src.benchmark.adapters:textcnn --run-name bench_textcnn_cpu
Imports are lazy because those modules live on other feature branches until merged. Checkpoints are not in git:
obtain them from the team store (see results/transformers/HANDOFF.md and results/baselines/README.md) and keep the
documented outputs/ paths. Override with env vars BENCH_CHECKPOINT (baselines) or BENCH_RUN_DIR (transformers). The device comes from BENCH_DEVICE, which benchmark_models.py sets from --device.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEVICE = lambda: os.environ.get("BENCH_DEVICE", "cpu")  # set by benchmark_models.py from --device
TRANSFORMER_RUNS = {
    "distilberturk": "distilberturk_sweep_lr3e5_bs16_seed42",
    "berturk": "berturk_sweep_lr3e5_bs16_seed42",
}


class BaselineAdapter:
    precision = "fp32"

    def __init__(self, name, device="cpu"):
        self.name, self.device, self.model = name, device, None

    def load(self):
        from src.models.predict_baselines import CHECKPOINTS, load_model
        checkpoint = os.environ.get("BENCH_CHECKPOINT")
        self.checkpoint_path = Path(checkpoint) if checkpoint else CHECKPOINTS[self.name]
        self.model = load_model(self.name, device=self.device, checkpoint=self.checkpoint_path)
        self.parameter_count = None if self.name == "tfidf" else _count_neural_parameters(self.checkpoint_path)

    def predict(self, texts):
        from src.models.predict_baselines import predict_batch
        records = predict_batch(self.model, texts, [str(i) for i in range(len(texts))], batch_size=max(len(texts), 1))
        return [{"predicted_label": r["predicted_label"], "confidence": r["confidence"]} for r in records]


def _count_neural_parameters(path):
    summary = Path(path).with_name("summary.json")
    if summary.is_file():
        import json
        return json.loads(summary.read_text(encoding="utf-8")).get("parameter_count")
    return None  # unavailable: no summary.json next to the checkpoint


class TransformerAdapter:
    def __init__(self, key, device="cpu"):
        self.key, self.device = key, device

    def load(self):
        import torch
        from src.models.predict_transformer import TransformerPredictor
        run_dir = Path(os.environ.get("BENCH_RUN_DIR") or ROOT / "outputs" / "transformer" / TRANSFORMER_RUNS[self.key])
        self.checkpoint_path = run_dir / "best"
        self.predictor = TransformerPredictor(run_dir, device=self.device)
        self.parameter_count = sum(p.numel() for p in self.predictor.model.parameters())
        self.precision = str(next(self.predictor.model.parameters()).dtype).replace("torch.", "")
        self._torch = torch

    def prepare(self, texts):
        """Tokenize outside the timer (same truncation as TransformerPredictor)."""
        return self.predictor.tokenizer(texts, padding=True, truncation=True, max_length=self.predictor.max_length,
                                        return_tensors="pt").to(self.predictor.device)

    def run_prepared(self, batch):
        """Forward pass + softmax only; mirrors TransformerPredictor.predict without tokenization."""
        with self._torch.inference_mode():
            confidence, prediction = self.predictor.model(**batch).logits.softmax(dim=1).max(dim=1)
        return [{"predicted_label": self.predictor.labels[i], "confidence": c} for i, c in zip(prediction.tolist(), confidence.tolist())]

    def predict(self, texts):
        frame = pd.DataFrame({"sample_id": [str(i) for i in range(len(texts))], "text": texts})
        out = self.predictor.predict(frame, batch_size=max(len(texts), 1))
        return out[["predicted_label", "confidence"]].to_dict("records")


def tfidf():
    return BaselineAdapter("tfidf", DEVICE())


def textcnn():
    return BaselineAdapter("textcnn", DEVICE())


def bilstm():
    return BaselineAdapter("bilstm", DEVICE())


def distilberturk():
    return TransformerAdapter("distilberturk", DEVICE())


def berturk():
    return TransformerAdapter("berturk", DEVICE())
