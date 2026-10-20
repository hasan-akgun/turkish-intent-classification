
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw" / "massive_tr"
PROCESSED_DIR = ROOT / "data" / "processed"
CONFIG_DIR = ROOT / "configs"

BASE_URL = "hf://datasets/AmazonScience/massive@refs/convert/parquet/tr-TR"

DATA_FILES = {
    "train": f"{BASE_URL}/train/0000.parquet",
    "validation": f"{BASE_URL}/validation/0000.parquet",
    "test": f"{BASE_URL}/test/0000.parquet"
}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("parquet", data_files=DATA_FILES)
    intent_names = dataset["train"].features["intent"].names

    # Orijinal veri setini yerel olarak sakla.
    dataset.save_to_disk(str(RAW_DIR))

    # Bütün modellerin kullanacağı sınıf eşlemesi.
    label_to_id = {name: index for index, name in enumerate(intent_names)}

    with open(CONFIG_DIR / "label_to_id.json", "w", encoding="utf-8") as file:
        json.dump(label_to_id, file, ensure_ascii=False, indent=2)

    # Resmî veri bölmelerini koru.
    for split_name, split in dataset.items():
        df = pd.DataFrame({
            "sample_id": [f"{split_name}_{row_id}" for row_id in split["id"]],
            "text": split["utt"],
            "label": [intent_names[intent_id] for intent_id in split["intent"]]
        })

        output_path = PROCESSED_DIR / f"{split_name}.csv"
        df.to_csv(output_path, index=False, encoding="utf-8")

        print(f"{split_name}: {len(df)} örnek -> {output_path}")

    print(f"\nToplam sınıf: {len(intent_names)}")
    print("Veri hazırlama tamamlandı.")


if __name__ == "__main__":
    main()
