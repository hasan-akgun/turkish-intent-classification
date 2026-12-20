"""Confidence-based OOD rejection with MSP (default) or energy score.

MSP   : confidence = max softmax probability, ood_score = 1 - confidence.
        Accept if confidence >= confidence_threshold (equivalently ood_score <= 1 - confidence_threshold).
Energy: needs logit_<intent> columns in configs/label_to_id.json order;
        ood_score = -T * logsumexp(logits / T) (higher = more OOD-like). Additional target, not required.

The threshold is selected on validation only (ID validation predictions plus OOD validation predictions),
then frozen and applied to any other files given with --apply. Test must not influence the selection.

Input prediction CSVs (from model owners): sample_id, predicted_label, confidence [, logit_*] [, status]

Example:
    python src/ood/detect_ood.py --name textcnn_msp \
        --id-val outputs/predictions/textcnn_validation.csv \
        --ood-val outputs/predictions/textcnn_ood_validation.csv \
        --apply outputs/predictions/textcnn_test.csv outputs/predictions/textcnn_ood_test.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_ood import UNKNOWN, check_coverage, compute_metrics, ok_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def ood_scores(frame, method="msp", temperature=1.0):
    if method == "msp":
        if "confidence" not in frame.columns:
            raise ValueError("MSP needs a confidence column")
        return 1.0 - pd.to_numeric(frame["confidence"], errors="coerce").to_numpy(float)
    if method == "energy":
        columns = [c for c in frame.columns if c.startswith("logit_")]
        if not columns:
            raise ValueError("Energy needs logit_<intent> columns")
        logits = frame[columns].to_numpy(float) / temperature
        peak = logits.max(axis=1, keepdims=True)
        return -temperature * (peak + np.log(np.exp(logits - peak).sum(axis=1, keepdims=True))).ravel()
    raise ValueError(f"Unknown method: {method}")


def choose_threshold(id_scores, ood_scores_, id_accept_target=None, criterion="id_accept"):
    """Return t; an example is accepted when ood_score <= t."""
    id_scores, ood_scores_ = id_scores[~np.isnan(id_scores)], ood_scores_[~np.isnan(ood_scores_)]
    if criterion == "id_accept":
        return float(np.quantile(id_scores, id_accept_target, method="higher"))
    if criterion == "youden":
        best_threshold, best_j = None, -np.inf
        for threshold in np.unique(np.r_[id_scores, ood_scores_]):
            j = (ood_scores_ > threshold).mean() - (id_scores > threshold).mean()
            if j > best_j:
                best_threshold, best_j = threshold, j
        return float(best_threshold)
    raise ValueError(f"Unknown criterion: {criterion}")


def apply_threshold(frame, scores, threshold):
    keep = [c for c in ["sample_id", "predicted_label", "confidence", "status", "model_version"] if c in frame.columns]
    out = frame[keep].copy()
    out["ood_score"] = scores
    valid = ok_mask(frame) & ~np.isnan(scores)
    out["accepted"] = np.where(valid, scores <= threshold, None)
    out["final_label"] = np.where(~valid, "", np.where(scores <= threshold, out["predicted_label"], UNKNOWN))
    return out


def read_predictions(path):
    return pd.read_csv(path, dtype={"sample_id": str, "predicted_label": str}, keep_default_na=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Run name, e.g. textcnn_msp")
    parser.add_argument("--id-val", required=True)
    parser.add_argument("--ood-val", required=True)
    parser.add_argument("--method", choices=["msp", "energy"], default="msp")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--criterion", choices=["id_accept", "youden"], default="id_accept")
    parser.add_argument("--id-accept-target", type=float, default=0.95,
                        help="Share of validation ID examples to accept (agree on this with the team)")
    parser.add_argument("--apply", nargs="*", default=[], help="Other prediction files to score with the frozen threshold")
    parser.add_argument("--out-dir", default=str(ROOT / "outputs" / "ood"))
    parser.add_argument("--results-dir", default=str(ROOT / "results" / "ood"))
    args = parser.parse_args(argv)

    id_val, ood_val = read_predictions(args.id_val), read_predictions(args.ood_val)
    # Thresholds are selected on the whole validation split only, never on a partial file.
    check_coverage(id_val, read_predictions(ROOT / "data" / "processed" / "validation.csv")["sample_id"], "ID validation")
    check_coverage(ood_val, read_predictions(ROOT / "data" / "ood" / "validation.csv")["sample_id"], "OOD validation")
    id_scores = ood_scores(id_val, args.method, args.temperature)
    ood_val_scores = ood_scores(ood_val, args.method, args.temperature)
    threshold = choose_threshold(id_scores[ok_mask(id_val)], ood_val_scores[ok_mask(ood_val)],
                                 args.id_accept_target, args.criterion)

    run_dir = Path(args.out_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    scored_id, scored_ood = apply_threshold(id_val, id_scores, threshold), apply_threshold(ood_val, ood_val_scores, threshold)
    scored_id.to_csv(run_dir / f"scored_{Path(args.id_val).name}", index=False)
    scored_ood.to_csv(run_dir / f"scored_{Path(args.ood_val).name}", index=False)
    for path in args.apply:
        frame = read_predictions(path)
        apply_threshold(frame, ood_scores(frame, args.method, args.temperature), threshold).to_csv(
            run_dir / f"scored_{Path(path).name}", index=False)

    summary = {
        "name": args.name, "method": args.method, "temperature": args.temperature,
        "criterion": args.criterion, "id_accept_target": args.id_accept_target,
        "ood_score_threshold": threshold,
        "confidence_threshold": 1.0 - threshold if args.method == "msp" else None,
        "score_orientation": "higher ood_score = more OOD-like; accept if ood_score <= threshold",
        "selected_on": {"id": args.id_val, "ood": args.ood_val},
        "validation_metrics": compute_metrics(scored_id, scored_ood),
        "scored_files": sorted(p.name for p in run_dir.glob("scored_*.csv")),
    }
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.results_dir) / f"{args.name}_threshold.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
