"""Blind annotation sheets for the OOD pool.

export: writes one CSV per annotator with only row_id and text, shuffled with a per-annotator seed,
        so annotators do not see the proposed ood_type or each other's labels.
merge : reads a filled sheet (label column: near, far, id or ambiguous) back into the pool column
        annotator_1, annotator_2 or adjudicated.

Examples:
    python src/ood/annotation_sheets.py export --pool data/ood/raw_pool.csv --annotator annotator_1 \
        --out outputs/ood/sheets/annotator_1.csv
    python src/ood/annotation_sheets.py merge --pool data/ood/raw_pool.csv --annotator annotator_1 \
        --sheet outputs/ood/sheets/annotator_1.csv
    python src/ood/annotation_sheets.py export --pool data/ood/raw_pool.csv --annotator adjudicated \
        --disagreements-only --out outputs/ood/sheets/adjudication.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

LABELS = {"near", "far", "id", "ambiguous"}
COLUMNS = {"annotator_1": 1, "annotator_2": 2, "adjudicated": 3}


def read_pool(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def export_sheet(pool, annotator, disagreements_only=False):
    frame = pool.reset_index().rename(columns={"index": "row_id"})
    if disagreements_only:
        first, second = frame["annotator_1"].str.strip(), frame["annotator_2"].str.strip()
        frame = frame[(first != "") & (second != "") & (first != second)]
        sheet = frame[["row_id", "text", "annotator_1", "annotator_2"]].copy()
    else:
        sheet = frame[["row_id", "text"]].copy()
    sheet["label"] = ""
    return sheet.sample(frac=1, random_state=COLUMNS[annotator]).reset_index(drop=True)


def merge_sheet(pool, sheet, annotator):
    sheet = sheet.copy()
    sheet["label"] = sheet["label"].str.strip().str.lower()
    filled = sheet[sheet["label"] != ""]
    bad = sorted(set(filled["label"]) - LABELS)
    if bad:
        raise ValueError(f"Unknown labels {bad}; use near, far, id or ambiguous")
    row_ids = filled["row_id"].astype(int)
    if row_ids.duplicated().any() or not row_ids.between(0, len(pool) - 1).all():
        raise ValueError("Sheet row_id values must be unique pool row indices")
    if not (pool.loc[row_ids, "text"].to_numpy() == filled["text"].to_numpy()).all():
        raise ValueError("Sheet text does not match the pool; was the pool edited after export?")
    merged = pool.copy()
    merged.loc[row_ids, annotator] = filled["label"].to_numpy()
    return merged, len(filled), len(sheet) - len(filled)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "merge"])
    parser.add_argument("--pool", default="data/ood/raw_pool.csv")
    parser.add_argument("--annotator", required=True, choices=sorted(COLUMNS))
    parser.add_argument("--out")
    parser.add_argument("--sheet")
    parser.add_argument("--disagreements-only", action="store_true")
    args = parser.parse_args(argv)

    pool = read_pool(args.pool)
    if args.command == "export":
        if not args.out:
            parser.error("export needs --out")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet = export_sheet(pool, args.annotator, args.disagreements_only)
        sheet.to_csv(out, index=False, encoding="utf-8")
        print(f"Wrote {len(sheet)} rows to {out}")
        return 0
    if not args.sheet:
        parser.error("merge needs --sheet")
    merged, done, empty = merge_sheet(pool, read_pool(args.sheet), args.annotator)
    merged.to_csv(args.pool, index=False, encoding="utf-8")
    print(f"Merged {done} labels into {args.annotator}; {empty} rows still empty")
    return 0


if __name__ == "__main__":
    sys.exit(main())
