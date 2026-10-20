import hashlib
import json
import unicodedata
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
CONFIG_PATH = ROOT / "configs" / "label_to_id.json"
OUTPUT_DIR = ROOT / "outputs" / "data_analysis"
SPLITS = ("train", "validation", "test")


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze_split(name, df, valid_labels, csv_path):
    words = df["text"].str.split().str.len()
    chars = df["text"].str.len()
    labels_per_text = df.groupby("_normalized")["label"].nunique()

    return {
        "row_count": len(df),
        "unique_intents": int(df["label"].nunique()),
        "missing_text": int(df["text"].str.strip().eq("").sum()),
        "missing_label": int(df["label"].str.strip().eq("").sum()),
        "duplicate_sample_ids": int(df["sample_id"].duplicated().sum()),
        "duplicate_text_occurrences": int(df["text"].duplicated().sum()),
        "normalized_duplicate_occurrences": int(df["_normalized"].duplicated().sum()),
        "texts_with_conflicting_labels": int(labels_per_text.gt(1).sum()),
        "unknown_labels": sorted(set(df["label"]) - valid_labels),
        "word_length": {
            "min": int(words.min()),
            "mean": round(float(words.mean()), 2),
            "median": float(words.median()),
            "p95": float(words.quantile(0.95)),
            "max": int(words.max()),
        },
        "character_length": {
            "min": int(chars.min()),
            "mean": round(float(chars.mean()), 2),
            "max": int(chars.max()),
        },
        "csv_sha256": sha256_file(csv_path),
    }


def analyze_overlaps(datasets):
    overlap_rows = []
    example_rows = []

    for left_name, right_name in combinations(SPLITS, 2):
        left = datasets[left_name]
        right = datasets[right_name]

        exact = (set(left["text"]) & set(right["text"])) - {""}
        normalized = (set(left["_normalized"]) & set(right["_normalized"])) - {""}

        left_labels = left.groupby("_normalized")["label"].agg(set).to_dict()
        right_labels = right.groupby("_normalized")["label"].agg(set).to_dict()
        conflicting = sum(len(left_labels[key] | right_labels[key]) > 1 for key in normalized)

        overlap_rows.append({
            "split_a": left_name,
            "split_b": right_name,
            "exact_shared_texts": len(exact),
            "normalized_shared_texts": len(normalized),
            "conflicting_label_groups": conflicting,
        })

        left_unique = left.drop_duplicates("_normalized").set_index("_normalized")
        right_unique = right.drop_duplicates("_normalized").set_index("_normalized")

        for key in sorted(normalized)[:30]:
            a = left_unique.loc[key]
            b = right_unique.loc[key]
            example_rows.append({
                "split_a": left_name,
                "split_b": right_name,
                "sample_id_a": a["sample_id"],
                "sample_id_b": b["sample_id"],
                "text_a": a["text"],
                "text_b": b["text"],
                "labels_a": ", ".join(sorted(left_labels[key])),
                "labels_b": ", ".join(sorted(right_labels[key])),
            })

    return pd.DataFrame(overlap_rows), pd.DataFrame(example_rows, columns=[
        "split_a", "split_b", "sample_id_a", "sample_id_b", "text_a", "text_b", "labels_a", "labels_b"
    ])


def make_plots(datasets, class_distribution):
    chart_data = class_distribution.sort_values("train")
    fig, ax = plt.subplots(figsize=(11, 16))
    ax.barh(chart_data["intent"], chart_data["train"])
    ax.set_title("MASSIVE Turkish - Train intent distribution")
    ax.set_xlabel("Number of examples")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "intent_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for split_name, df in datasets.items():
        lengths = df["text"].str.split().str.len()
        ax.hist(lengths, bins=30, histtype="step", linewidth=1.8, label=split_name, density=True)
    ax.set_title("MASSIVE Turkish - Text length distribution")
    ax.set_xlabel("Words per utterance")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "text_lengths.png", dpi=160)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    label_to_id = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    intent_names = [name for name, _ in sorted(label_to_id.items(), key=lambda item: item[1])]
    valid_labels = set(intent_names)

    datasets = {}
    summary = {}
    class_distribution = pd.DataFrame({"intent": intent_names})

    for name in SPLITS:
        csv_path = DATA_DIR / f"{name}.csv"
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8")
        required_columns = {"sample_id", "text", "label"}
        if not required_columns.issubset(df.columns):
            raise ValueError(f"{csv_path}: missing columns {required_columns - set(df.columns)}")
        if df.empty:
            raise ValueError(f"{csv_path}: empty dataset")

        df["_normalized"] = df["text"].map(normalize_text)
        datasets[name] = df
        summary[name] = analyze_split(name, df, valid_labels, csv_path)
        counts = df["label"].value_counts()
        class_distribution[name] = class_distribution["intent"].map(counts).fillna(0).astype(int)

    class_distribution.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False, encoding="utf-8-sig")

    overlap_df, example_df = analyze_overlaps(datasets)
    overlap_df.to_csv(OUTPUT_DIR / "split_overlap.csv", index=False, encoding="utf-8-sig")
    example_df.to_csv(OUTPUT_DIR / "overlap_examples.csv", index=False, encoding="utf-8-sig")

    summary["total_rows"] = sum(summary[name]["row_count"] for name in SPLITS)
    summary["total_label_definitions"] = len(intent_names)
    summary["overlaps"] = overlap_df.to_dict(orient="records")
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    make_plots(datasets, class_distribution)

    print(f"Total rows: {summary['total_rows']}")
    print(f"Defined intents: {len(intent_names)}")
    for name in SPLITS:
        s = summary[name]
        print(f"\n{name}: {s['row_count']} rows, {s['unique_intents']} intents")
        print(f"  Empty text: {s['missing_text']} | empty label: {s['missing_label']} | duplicate IDs: {s['duplicate_sample_ids']}")
        print(f"  Repeated texts: {s['duplicate_text_occurrences']} | normalized repeated texts: {s['normalized_duplicate_occurrences']}")
        print(f"  Same text, different labels: {s['texts_with_conflicting_labels']}")
        print(f"  Word length: mean {s['word_length']['mean']}, p95 {s['word_length']['p95']}, max {s['word_length']['max']}")
        print(f"  Unknown labels: {s['unknown_labels']}")

    print("\nCross-split overlaps (unique texts):")
    print(overlap_df.to_string(index=False))
    print(f"\nReports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
