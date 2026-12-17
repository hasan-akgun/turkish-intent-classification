"""OOD evaluation, separate from the strict closed-set evaluator (src/evaluation/evaluate.py).

Positive class = OOD. Score orientation: higher ood_score = more OOD-like.
Prediction CSVs: sample_id, predicted_label, [ood_score], [accepted], [status]
- accepted missing -> an example is rejected when predicted_label == UNKNOWN (LLM decisions).
- status missing   -> every row counts as ok. Rows with status invalid/error are failures:
  they are neither acceptances nor legitimate UNKNOWN rejections.

All rates use the full attempted count as denominator:
- id_false_rejection_rate : ok & rejected ID / all ID
- coverage                : ok & accepted ID / all ID
- accepted_accuracy       : correct / ok & accepted ID (valid-only; read together with coverage)
- end_to_end_accuracy     : correct & accepted / all ID (rejections and failures count as wrong)
- ood_false_acceptance_rate: ok & accepted OOD / all OOD
- ood_correct_rejection_rate: ok & rejected OOD / all OOD
- *_failure_rate          : invalid/error rows / all
- auroc, aupr_ood         : only with continuous ood_score (never for LLM decisions), on ok rows

Example:
    python src/ood/evaluate_ood.py --name textcnn_msp_validation --split validation \
        --id-preds outputs/ood/textcnn_msp/scored_id_validation.csv \
        --ood-preds outputs/ood/textcnn_msp/scored_ood_validation.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
UNKNOWN = "UNKNOWN"
FAILURE_STATUSES = {"invalid", "error"}


def ok_mask(frame):
    if "status" not in frame.columns:
        return np.ones(len(frame), dtype=bool)
    return ~frame["status"].astype(str).str.strip().str.lower().isin(FAILURE_STATUSES).to_numpy()


def accepted_mask(frame):
    if "accepted" in frame.columns:
        return frame["accepted"].astype(str).str.strip().str.lower().isin({"1", "true", "yes"}).to_numpy()
    return (frame["predicted_label"].astype(str).str.strip().str.upper() != UNKNOWN).to_numpy()


def rate(numerator, denominator):
    return float(numerator) / denominator if denominator else None


def compute_metrics(id_frame, ood_frame, gold=None):
    id_ok, ood_ok = ok_mask(id_frame), ok_mask(ood_frame)
    id_acc, ood_acc = accepted_mask(id_frame) & id_ok, accepted_mask(ood_frame) & ood_ok
    n_id, n_ood = len(id_frame), len(ood_frame)
    metrics = {
        "n_id": n_id,
        "n_ood": n_ood,
        "id_false_rejection_rate": rate((id_ok & ~id_acc).sum(), n_id),
        "id_failure_rate": rate((~id_ok).sum(), n_id),
        "coverage": rate(id_acc.sum(), n_id),
        "ood_false_acceptance_rate": rate(ood_acc.sum(), n_ood),
        "ood_correct_rejection_rate": rate((ood_ok & ~ood_acc).sum(), n_ood),
        "ood_failure_rate": rate((~ood_ok).sum(), n_ood),
    }
    if gold is not None and n_id:
        truth = id_frame["sample_id"].map(gold)
        if truth.isna().any():
            raise ValueError(f"{int(truth.isna().sum())} ID predictions have no gold label")
        correct = (id_frame["predicted_label"].astype(str) == truth).to_numpy()
        metrics["accepted_accuracy"] = rate((correct & id_acc).sum(), id_acc.sum())
        metrics["end_to_end_accuracy"] = rate((correct & id_acc).sum(), n_id)
    if "ood_score" in id_frame.columns and "ood_score" in ood_frame.columns and id_ok.any() and ood_ok.any():
        scores = np.r_[id_frame.loc[id_ok, "ood_score"].to_numpy(float), ood_frame.loc[ood_ok, "ood_score"].to_numpy(float)]
        labels = np.r_[np.zeros(id_ok.sum()), np.ones(ood_ok.sum())]
        metrics["auroc"] = float(roc_auc_score(labels, scores))
        metrics["aupr_ood"] = float(average_precision_score(labels, scores))
    return metrics


def evaluate(id_frame, ood_frame, ood_data=None, gold=None):
    for name, frame in [("ID", id_frame), ("OOD", ood_frame)]:
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate sample_id in {name} predictions")
    result = {"overall": compute_metrics(id_frame, ood_frame, gold)}
    if ood_data is not None:
        expected, given = set(ood_data["sample_id"]), set(ood_frame["sample_id"])
        if expected != given:
            raise ValueError(f"OOD coverage mismatch: missing={len(expected - given)}, extra={len(given - expected)}")
        types = ood_frame["sample_id"].map(ood_data.set_index("sample_id")["ood_type"])
        for ood_type in ["near", "far"]:
            subset = ood_frame[(types == ood_type).to_numpy()]
            if len(subset):
                metrics = compute_metrics(id_frame, subset)
                result[ood_type] = {k: v for k, v in metrics.items() if not k.startswith(("id_", "coverage", "n_id"))}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Result name, e.g. textcnn_msp_validation")
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--id-preds", required=True)
    parser.add_argument("--ood-preds", required=True)
    parser.add_argument("--no-gold", action="store_true", help="Skip accepted/end-to-end accuracy")
    parser.add_argument("--results-dir", default=str(ROOT / "results" / "ood"))
    args = parser.parse_args(argv)

    id_frame = pd.read_csv(args.id_preds, dtype={"sample_id": str, "predicted_label": str}, keep_default_na=False)
    ood_frame = pd.read_csv(args.ood_preds, dtype={"sample_id": str, "predicted_label": str}, keep_default_na=False)
    ood_data = pd.read_csv(ROOT / "data" / "ood" / f"{args.split}.csv", dtype=str, keep_default_na=False)
    gold = None
    if not args.no_gold:
        gold = pd.read_csv(ROOT / "data" / "processed" / f"{args.split}.csv", dtype=str,
                           keep_default_na=False).set_index("sample_id")["label"]

    result = evaluate(id_frame, ood_frame, ood_data, gold)
    result.update({"name": args.name, "split": args.split, "id_preds": args.id_preds, "ood_preds": args.ood_preds})
    if "ood_score" not in id_frame.columns:
        result["note"] = "No continuous ood_score: decision rates only, AUROC/AUPR not computed."

    out = Path(args.results_dir) / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
