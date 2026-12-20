"""Build the final comparison from tracked summaries without running evaluation."""

import csv
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[2] / "results"
BENCHMARK = RESULTS / "llm_benchmark"

# Model, benchmark row, frozen rejection score.
LOCAL_MODELS = (
    ("tfidf", "tfidf_charwb35_c5_seed42", "msp"),
    ("textcnn", "textcnn_lr002_seed42", "msp"),
    ("bilstm", "bilstm_lr002_seed42", "msp"),
    ("distilberturk", "distilberturk_sweep_lr3e5_bs16_seed42_freeze_reload", "energy"),
    ("berturk", "berturk_sweep_lr3e5_bs16_seed42_freeze_reload", "energy"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_by_model(path):
    with path.open(encoding="utf-8", newline="") as source:
        return {row["model"]: row for row in csv.DictReader(source)}


def ood_fields(report):
    overall = report["overall"]
    return {
        "id_coverage": overall["coverage"],
        "id_failure_rate": overall["id_failure_rate"],
        "id_false_rejection": overall["id_false_rejection_rate"],
        "ood_test_rows": overall["n_ood"],
        "ood_false_acceptance": overall["ood_false_acceptance_rate"],
        "ood_near_false_acceptance": report["near"]["ood_false_acceptance_rate"],
        "ood_far_false_acceptance": report["far"]["ood_false_acceptance_rate"],
        "auroc": overall.get("auroc", "n/a"),
        "aupr_ood": overall.get("aupr_ood", "n/a"),
    }


def build_rows():
    baseline = read_csv_by_model(RESULTS / "baselines/final_test/summary.csv")
    transformers = read_json(RESULTS / "transformers/final_test_results.json")["runs"]
    timings = read_csv_by_model(BENCHMARK / "comparison_validation.csv")
    rows = []
    for model, timing_key, score in LOCAL_MODELS:
        metrics = baseline[model] if model in baseline else transformers[model]["metrics"]
        ood = read_json(RESULTS / f"ood/{model}_{score}_test_final.json")
        timing = timings[timing_key]
        rows.append({
            "model": model,
            "mode": "Closed-set quality + frozen rejection",
            "id_test_rows": int(metrics["samples"]),
            "id_test_accuracy": float(metrics["accuracy"]),
            "id_test_macro_f1_60": float(metrics["macro_f1_60"]),
            "ood_score": score,
            **ood_fields(ood),
            "cpu_b1_p50_ms": float(timing["p50_ms"]),
            "cpu_b1_p95_ms": float(timing["p95_ms"]),
            "params": timing["params"],
            "checkpoint_mb": float(timing["checkpoint_mb"]),
            "tokens": "n/a",
            "cost_usd": "n/a (local)",
        })

    id_only = read_json(BENCHMARK / "runs/llm_codex_testfull_v2_zeroshot/test_summary.json")
    unknown_id = read_json(BENCHMARK / "runs/llm_codex_testfull_v2_unknown/test_summary.json")
    unknown_ood = read_json(BENCHMARK / "runs/llm_codex_oodtest_v2_unknown/test_summary.json")
    unknown_decisions = read_json(RESULTS / "ood/llm_codex_v2_unknown_test.json")
    for mode, run in (("ID-only", id_only), ("UNKNOWN-enabled", unknown_id)):
        metrics = run["metrics"]
        use_unknown = run["allow_unknown"]
        if use_unknown:
            decisions = ood_fields(unknown_decisions)
            tokens = run["tokens"]["total_reported_by_codex_exec"] + unknown_ood["tokens"]["total_reported_by_codex_exec"]
        else:
            decisions = dict.fromkeys(ood_fields(unknown_decisions), "n/a")
            decisions["id_coverage"] = metrics["coverage"]
            decisions["id_failure_rate"] = (metrics["error"] + metrics["invalid"]) / metrics["attempted"]
            tokens = run["tokens"]["total_reported_by_codex_exec"]
        rows.append({
            "model": f"Codex {run['model_version']} (zero-shot, prompt v2)",
            "mode": mode,
            "id_test_rows": metrics["attempted"],
            "id_test_accuracy": metrics["accuracy_failures_incorrect"],
            "id_test_macro_f1_60": metrics["macro_f1_60_failures_incorrect"],
            "ood_score": "UNKNOWN decision" if use_unknown else "n/a",
            **decisions,
            "cpu_b1_p50_ms": "unavailable",
            "cpu_b1_p95_ms": "unavailable",
            "params": "unavailable",
            "checkpoint_mb": "unavailable",
            "tokens": tokens,
            "cost_usd": "unavailable (subscription)",
        })
    return rows


def markdown_row(values):
    cells = (f"{value:.4f}" if isinstance(value, float) else str(value) for value in values)
    return "| " + " | ".join(cells) + " |\n"


def main():
    rows = build_rows()
    columns = list(rows[0])
    target = RESULTS / "final_test"
    target.mkdir(parents=True, exist_ok=True)
    with (target / "final_comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    notes = (
        "\nLocal ID quality is measured before rejection. ID decision coverage and false rejection "
        "use the frozen rejection rule. CPU timings use the common validation workload.\n\n"
        "For Codex, ID accuracy and Macro-F1 count failures and any ID UNKNOWN decisions as wrong. "
        "Coverage is the share of ID rows with an accepted label. The UNKNOWN-enabled token "
        "total includes the separate OOD package.\n"
    )
    with (target / "final_comparison.md").open("w", encoding="utf-8", newline="\n") as output:
        output.write(markdown_row(columns))
        output.write(markdown_row(["---"] * len(columns)))
        output.writelines(markdown_row(row[column] for column in columns) for row in rows)
        output.write(notes)


if __name__ == "__main__":
    main()
