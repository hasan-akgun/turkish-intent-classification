"""Local inference benchmark skeleton.

Model owners provide an adapter: a Python factory "package.module:function" that returns an
object with   load() -> None   and   predict(texts: list[str]) -> list[dict]   (one record per
input, same order, keys: predicted_label, confidence). Optional attributes: parameter_count,
checkpoint_path, precision. Loading, warm-up and timed inference are measured separately.
Latency of predict() includes tokenization/preprocessing. An adapter may also provide
prepare(texts) -> prepared and run_prepared(prepared) -> list[dict]; then a second, inference-only
latency (preprocessing done outside the timer) is reported. Without that hook it is "unavailable".

Smoke test:  python -m src.benchmark.benchmark_models --adapter src.benchmark.benchmark_models:dummy_adapter --run-name bench_dummy
"""
import argparse
import importlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs" / "benchmark"


class DummyAdapter:
    """Placeholder adapter for plumbing tests only; its numbers mean nothing."""
    parameter_count = 0
    checkpoint_path = None

    def load(self):
        pass

    def predict(self, texts):
        return [{"predicted_label": "general_quirky", "confidence": None} for _ in texts]

    def prepare(self, texts):
        return list(texts)

    def run_prepared(self, prepared):
        return self.predict(prepared)


def dummy_adapter():
    return DummyAdapter()


def hardware_info():
    info = {"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.processor() or None,
            "logical_cores": os.cpu_count(), "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2),
            "gpu": None, "torch": None}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def checkpoint_size_mb(path):
    if not path:
        return None
    path = Path(path)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return round(sum(p.stat().st_size for p in files) / 1e6, 2) if files else None


def timed_calls(adapter, texts, batch_size, sync, inference_only=False):
    latencies = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        if inference_only:
            batch = adapter.prepare(batch)  # preprocessing happens outside the timer
        sync()
        t0 = time.perf_counter()
        out = adapter.run_prepared(batch) if inference_only else adapter.predict(batch)
        sync()
        latencies.append((time.perf_counter() - t0) * 1000)
        assert len(out) == len(texts[start:start + batch_size]), "adapter must return one record per input"
    return latencies


def make_sync(device):
    if device == "cuda":
        import torch
        return torch.cuda.synchronize
    return lambda: None


def percentile_summary(latencies, batch_size, n_examples):
    arr = np.array(latencies)
    return {"batch_size": batch_size, "calls": len(arr), "p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)) if len(arr) >= 100 else None,
            "throughput_examples_per_s": float(n_examples / (arr.sum() / 1000))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="module:factory returning an adapter")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="fixed CPU thread count (recorded)")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1], help="CPU: 1; GPU: 1 8 16 32 if feasible")
    parser.add_argument("--n-examples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20, help="number of examples in the single warm-up call")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["BENCH_DEVICE"] = args.device
    try:
        import torch
        torch.set_num_threads(args.threads)
    except ImportError:
        pass

    module_name, factory_name = args.adapter.split(":")
    process = psutil.Process()
    rss_before = process.memory_info().rss
    t0 = time.perf_counter()
    adapter = getattr(importlib.import_module(module_name), factory_name)()
    adapter.load()
    load_s = time.perf_counter() - t0
    rss_after_load = process.memory_info().rss

    frame = pd.read_csv(DATA_DIR / f"{args.split}.csv", dtype=str, keep_default_na=False)
    texts = frame.sample(n=min(args.n_examples, len(frame)), random_state=args.seed)["text"].tolist()
    sync = make_sync(args.device)

    t0 = time.perf_counter()  # warm-up kept separate; first call also reflects cold-start cost
    adapter.predict(texts[:max(args.warmup, 1)])
    sync()
    warmup_s = time.perf_counter() - t0

    results = [percentile_summary(timed_calls(adapter, texts, bs, sync), bs, len(texts)) for bs in args.batch_sizes]
    has_hook = hasattr(adapter, "prepare") and hasattr(adapter, "run_prepared")
    inference_only = ([percentile_summary(timed_calls(adapter, texts, bs, sync, inference_only=True), bs, len(texts)) for bs in args.batch_sizes]
                      if has_hook else "unavailable (adapter has no prepare/run_prepared hook)")
    vram = None
    if args.device == "cuda":
        import torch
        vram = {"max_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1)}

    summary = {
        "run_name": args.run_name, "adapter": args.adapter, "split": args.split, "device": args.device, "threads": args.threads,
        "examples_timed": len(texts), "timing_scope": "adapter.predict() wall time per call, includes tokenization/preprocessing; excludes load and warm-up",
        "load_time_s": round(load_s, 3), "warmup_time_s": round(warmup_s, 3), "latency": results, "latency_inference_only": inference_only,
        "rss_after_load_mb": round(rss_after_load / 1e6, 1), "rss_delta_load_mb": round((rss_after_load - rss_before) / 1e6, 1),
        "rss_end_mb": round(process.memory_info().rss / 1e6, 1), "vram": vram if vram else "unavailable (CPU run)",
        "parameter_count": getattr(adapter, "parameter_count", None),
        "checkpoint_size_mb": checkpoint_size_mb(getattr(adapter, "checkpoint_path", None)),
        "hardware": hardware_info(),
        "precision": getattr(adapter, "precision", "unavailable"),
    }
    out_dir = OUTPUT_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
