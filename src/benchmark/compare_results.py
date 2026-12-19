"""Aggregate ID metrics, LLM summaries and local benchmarks into one comparison table and plots.

Reads: outputs/metrics/<model>/<split>_metrics.json   (shared evaluator, local models)
       outputs/llm/<run>/<split>_summary.json          (evaluate_llm.py)
       outputs/benchmark/<run>/benchmark.json          (benchmark_models.py)
Map a benchmark run to a model with --pair model=bench_run. Missing values stay "unavailable".
OOD results from Member 3 are not aggregated yet (schema pending).

Usage: python -m src.benchmark.compare_results --split validation --pair textcnn=bench_textcnn --out results/llm_benchmark
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
NA = "unavailable"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect(split, pairs):
    rows = []
    for metrics_path in sorted((OUTPUTS / "metrics").glob(f"*/{split}_metrics.json")):
        name, metrics = metrics_path.parent.name, load_json(metrics_path)
        bench = load_json(OUTPUTS / "benchmark" / pairs[name] / "benchmark.json") if name in pairs else None
        b1 = next((x for x in bench["latency"] if x["batch_size"] == 1), None) if bench else None
        rows.append({"model": name, "kind": "local", "scope": f"full {split} ({metrics['samples']})", "accuracy": metrics["accuracy"],
                     "macro_f1_60": metrics["macro_f1_60"], "coverage": 1.0, "p50_ms": b1["p50_ms"] if b1 else NA,
                     "p95_ms": b1["p95_ms"] if b1 else NA, "params": bench.get("parameter_count") if bench else NA,
                     "checkpoint_mb": bench.get("checkpoint_size_mb") if bench else NA, "cost_usd": NA,
                     "timing": "local CPU, adapter.predict()" if bench else NA})
    for summary_path in sorted((OUTPUTS / "llm").glob(f"*/{split}_summary.json")):
        s = load_json(summary_path)
        m = s["metrics"]
        rows.append({"model": f"{s['run_name']} ({s['model_version']})", "kind": "llm", "scope": s["subset"] + f", {s['mode']}",
                     "accuracy": m["accuracy_failures_incorrect"], "macro_f1_60": m["macro_f1_60_failures_incorrect"], "coverage": m["coverage"],
                     "p50_ms": (s["latency_ms_incl_network_and_retries"] or {}).get("p50", NA), "p95_ms": (s["latency_ms_incl_network_and_retries"] or {}).get("p95", NA),
                     "params": NA, "checkpoint_mb": NA, "cost_usd": s["pricing"]["estimated_cost_usd"] if s["pricing"]["estimated_cost_usd"] is not None else NA,
                     "timing": "API round trip incl. network/retries (not comparable to local)" if s["latency_ms_incl_network_and_retries"] else "not measurable (manual chat run)"})
    return pd.DataFrame(rows).fillna(NA)


def plot(table, path):
    numeric = table[pd.to_numeric(table["p50_ms"], errors="coerce").notna()].copy()
    if numeric.empty:
        return False
    fig, ax = plt.subplots(figsize=(7, 5))
    for kind, marker in (("local", "o"), ("llm", "s")):
        part = numeric[numeric["kind"] == kind]
        ax.scatter(part["p50_ms"].astype(float), part["macro_f1_60"], marker=marker, label=kind)
        for _, row in part.iterrows():
            ax.annotate(row["model"], (float(row["p50_ms"]), row["macro_f1_60"]), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("p50 latency (ms, log) - local and API timings are NOT equivalent")
    ax.set_ylabel("Macro-F1 (60 classes; subsets noted in table)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--pair", action="append", default=[], help="model=benchmark_run_name")
    parser.add_argument("--out", default="results/llm_benchmark")
    args = parser.parse_args()
    pairs = dict(item.split("=", 1) for item in args.pair)
    table = collect(args.split, pairs)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if table.empty:
        print("No results found under outputs/. Nothing to compare.")
        return
    table.to_csv(out / f"comparison_{args.split}.csv", index=False)
    (out / f"comparison_{args.split}.md").write_text(table.to_markdown(index=False, floatfmt=".4f") if _has_tabulate() else table.to_string(index=False), encoding="utf-8")
    drew = plot(table, out / f"quality_vs_latency_{args.split}.png")
    print(table.to_string(index=False))
    print(f"Saved to {out}" + ("" if drew else " (no plot: no latency measurements yet)"))


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
