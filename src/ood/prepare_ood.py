"""Build the OOD validation/test splits from the annotation pool and run quality checks.

Input  : data/ood/raw_pool.csv
         text, ood_type, source, group_id, annotator_1, annotator_2, adjudicated [, second_pass_agrees]
         (annotator/adjudicated values: near, far, id, ambiguous; second_pass_agrees: yes/no for a second
         blind pass whose per-row labels are not stored, see docs/ood/annotation_policy.md)
Output : data/ood/validation.csv, data/ood/test.csv  (sample_id,text,ood_type,source,group_id)
         data/ood/reserve.csv, data/ood/excluded.csv, results/ood/data_report.json

Rules (docs/workstreams/03-ood.md):
- Paraphrase groups (group_id) never cross validation/test.
- Each split is balanced near/far (default 100 + 100).
- An existing test.csv is frozen: it is not overwritten without --overwrite-test.
- Exact duplicates (Turkish-aware normalisation) and overlaps with official ID splits are dropped.

Example:
    python src/ood/prepare_ood.py --pool data/ood/raw_pool.csv --require-review
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OOD_TYPES = ["far", "near"]
VALID_LABELS = set(OOD_TYPES) | {"id", "ambiguous"}
OUT_COLUMNS = ["sample_id", "text", "ood_type", "source", "group_id"]
ID_SPLITS = [ROOT / "data" / "processed" / f"{name}.csv" for name in ("train", "validation", "test")]


def tr_normalize(text):
    """Turkish-aware lowercasing plus punctuation/whitespace cleanup, used for duplicate checks."""
    text = unicodedata.normalize("NFC", str(text)).replace("İ", "i").replace("I", "ı").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().lower()


def resolve_label(row):
    """Return (final_label, review_status).

    Status is adjudicated, agreed, agreed_second_pass, single, unreviewed or disagreement. agreed_second_pass
    means annotator_1 is set and a second blind pass recorded only as agreeing (second_pass_agrees = yes).
    """
    adjudicated = clean(row.get("adjudicated"))
    first, second = clean(row.get("annotator_1")), clean(row.get("annotator_2"))
    if adjudicated:
        return adjudicated, "adjudicated"
    if first and second:
        return (first, "agreed") if first == second else ("", "disagreement")
    agrees = clean(row.get("second_pass_agrees"))
    if first and agrees == "yes":
        return first, "agreed_second_pass"
    if first and agrees == "no":
        return "", "disagreement"
    if first or second:
        return first or second, "single"
    return clean(row.get("ood_type")), "unreviewed"


def cohens_kappa(first, second):
    n = len(first)
    if n == 0:
        return None
    observed = sum(a == b for a, b in zip(first, second)) / n
    count_a, count_b = Counter(first), Counter(second)
    expected = sum(count_a[k] * count_b[k] for k in set(count_a) | set(count_b)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def assign_splits(frame, per_type, seed):
    """Assign whole paraphrase groups to validation/test; groups that do not fit go to reserve.

    A group is balanced under its majority ood_type, so a group whose rows were adjudicated to different types
    (one near, one far) still moves as one unit and can never sit in both splits.
    """
    rng = random.Random(seed)
    split = pd.Series("reserve", index=frame.index)
    groups = defaultdict(list)
    for index, group_id in frame["group_id"].items():
        groups[group_id].append(index)
    group_type = {g: frame.loc[rows, "ood_type"].value_counts().sort_index().idxmax() for g, rows in groups.items()}
    for ood_type in OOD_TYPES:
        order = sorted(g for g, t in group_type.items() if t == ood_type)
        rng.shuffle(order)
        counts = {"validation": 0, "test": 0}
        for group_id in order:
            size = len(groups[group_id])
            for name in sorted(counts, key=counts.get):
                if counts[name] + size <= per_type:
                    split.loc[groups[group_id]] = name
                    counts[name] += size
                    break
    return split


def near_duplicates_across_splits(frame, threshold=0.8):
    """Pairs of validation/test texts whose word sets overlap by at least `threshold` (Jaccard)."""
    def words(text):
        return set(tr_normalize(text).split())
    val = [(t, words(t)) for t in frame.loc[frame["split"] == "validation", "text"]]
    test = [(t, words(t)) for t in frame.loc[frame["split"] == "test", "text"]]
    pairs = []
    for text_a, a in val:
        for text_b, b in test:
            if a and b and len(a & b) / len(a | b) >= threshold:
                pairs.append([text_a, text_b])
    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", default=str(ROOT / "data" / "ood" / "raw_pool.csv"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "ood"))
    parser.add_argument("--report", default=str(ROOT / "results" / "ood" / "data_report.json"))
    parser.add_argument("--per-type", type=int, default=100, help="Target examples per ood_type in each split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--id-files", nargs="*", default=[str(p) for p in ID_SPLITS],
                        help="ID CSVs with a text column; exact overlaps are removed from OOD")
    parser.add_argument("--require-review", action="store_true",
                        help="Fail if any row lacks two-annotator review or has an unresolved disagreement")
    parser.add_argument("--overwrite-test", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if (out_dir / "test.csv").exists() and not args.overwrite_test:
        sys.exit(f"{out_dir / 'test.csv'} already exists (frozen). Pass --overwrite-test only if the team agreed.")

    pool = pd.read_csv(args.pool, dtype=str, keep_default_na=False)
    missing = {"text", "ood_type", "source", "group_id"} - set(pool.columns)
    if missing:
        sys.exit(f"Pool is missing columns: {sorted(missing)}")
    pool["text"] = pool["text"].str.strip()
    pool = pool[pool["text"] != ""].copy()
    pool[["final_label", "review_status"]] = pool.apply(resolve_label, axis=1, result_type="expand")

    report = {"pool_size": int(len(pool)), "review_status": pool["review_status"].value_counts().to_dict()}
    if {"annotator_1", "annotator_2"} <= set(pool.columns):
        both = pool[(pool["annotator_1"].map(clean) != "") & (pool["annotator_2"].map(clean) != "")]
        if len(both):
            first, second = both["annotator_1"].map(clean).tolist(), both["annotator_2"].map(clean).tolist()
            report["double_annotated"] = int(len(both))
            report["raw_agreement"] = round(sum(a == b for a, b in zip(first, second)) / len(first), 4)
            report["cohens_kappa"] = round(cohens_kappa(first, second), 4)

    invalid = pool[(pool["review_status"] != "disagreement") & ~pool["final_label"].isin(VALID_LABELS)]
    if len(invalid):
        sys.exit(f"Invalid labels {sorted(set(invalid['final_label']))}; allowed: {sorted(VALID_LABELS)}")

    pending = pool["review_status"].isin(["disagreement", "single", "unreviewed"])
    report["pending_review"] = int(pending.sum())
    if args.require_review and pending.any():
        sys.exit(f"{int(pending.sum())} rows lack two-annotator review or adjudication.")

    excluded_mask = pool["final_label"].isin({"id", "ambiguous"}) | (pool["review_status"] == "disagreement")
    excluded = pool[excluded_mask].copy()
    excluded["reason"] = excluded["final_label"].where(excluded["review_status"] != "disagreement", "disagreement")
    ood = pool[~excluded_mask].copy()
    ood["ood_type"] = ood["final_label"]
    ood["normalized"] = ood["text"].map(tr_normalize)

    duplicated = ood.duplicated("normalized", keep="first")
    groups_per_text = ood[ood["normalized"].isin(ood.loc[duplicated, "normalized"])].groupby("normalized")["group_id"].nunique()
    report["exact_duplicates_dropped"] = int(duplicated.sum())
    report["duplicates_across_groups"] = groups_per_text[groups_per_text > 1].index.tolist()
    ood = ood[~duplicated]

    id_texts = set()
    for path in args.id_files:
        if Path(path).exists():
            id_texts.update(pd.read_csv(path, dtype=str, keep_default_na=False)["text"].map(tr_normalize))
    overlap = ood["normalized"].isin(id_texts)
    report["id_overlap_dropped"] = ood.loc[overlap, "text"].tolist()
    ood = ood[~overlap]

    ood["split"] = assign_splits(ood, args.per_type, args.seed)
    placed = ood[ood["split"] != "reserve"]
    leakage = placed.groupby("group_id")["split"].nunique()
    report["group_leakage"] = leakage[leakage > 1].index.tolist()
    if report["group_leakage"]:
        sys.exit(f"Paraphrase groups crossed splits: {report['group_leakage']}")
    report["near_duplicates_across_splits"] = near_duplicates_across_splits(ood)

    out_dir.mkdir(parents=True, exist_ok=True)
    report["split_counts"] = {}
    for name, prefix in [("validation", "ood_val"), ("test", "ood_test")]:
        part = ood[ood["split"] == name].sort_values(["ood_type", "group_id", "text"]).reset_index(drop=True)
        part["sample_id"] = [f"{prefix}_{i + 1:03d}" for i in range(len(part))]
        part[OUT_COLUMNS].to_csv(out_dir / f"{name}.csv", index=False)
        report["split_counts"][name] = {t: int((part["ood_type"] == t).sum()) for t in OOD_TYPES}
    ood[ood["split"] == "reserve"][["text", "ood_type", "source", "group_id"]].to_csv(out_dir / "reserve.csv", index=False)
    excluded[["text", "source", "group_id", "reason"]].to_csv(out_dir / "excluded.csv", index=False)
    report["reserve"] = int((ood["split"] == "reserve").sum())
    report["excluded"] = int(len(excluded))
    report["warnings"] = [f"{name}/{t}: {count} < target {args.per_type}"
                          for name, counts in report["split_counts"].items()
                          for t, count in counts.items() if count < args.per_type]
    if report["near_duplicates_across_splits"]:
        report["warnings"].append(f"{len(report['near_duplicates_across_splits'])} validation/test text pairs look like "
                                  "paraphrases from different groups; review near_duplicates_across_splits")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
