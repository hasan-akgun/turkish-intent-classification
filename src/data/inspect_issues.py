
import json
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def main():
    label_to_id = json.loads((ROOT / "configs" / "label_to_id.json").read_text(encoding="utf-8"))
    all_labels = set(label_to_id)

    datasets = {}

    for name in ("train", "validation", "test"):
        df = pd.read_csv(DATA_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
        df["normalized_text"] = df["text"].map(normalize_text)
        datasets[name] = df

        missing = sorted(all_labels - set(df["label"]))

        print(f"\n{name.upper()}")
        print("Eksik intent sınıfları:", missing)

    train = datasets["train"]

    conflicts = train.groupby("normalized_text")["label"].nunique()
    conflicting_texts = conflicts[conflicts > 1].index

    print("\nTRAIN ETİKET ÇAKIŞMALARI")
    print(f"Toplam çakışan metin grubu: {len(conflicting_texts)}")

    for text in conflicting_texts:
        rows = train[train["normalized_text"] == text]
        labels = sorted(rows["label"].unique())

        print(f"\nMetin: {rows.iloc[0]['text']}")
        print(f"Etiketler: {labels}")
        print(f"Tekrar sayısı: {len(rows)}")


if __name__ == "__main__":
    main()
