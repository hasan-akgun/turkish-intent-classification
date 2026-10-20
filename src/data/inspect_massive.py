
from datasets import load_dataset

base_url = "hf://datasets/AmazonScience/massive@refs/convert/parquet/tr-TR"

data_files = {
    "train": f"{base_url}/train/0000.parquet",
    "validation": f"{base_url}/validation/0000.parquet",
    "test": f"{base_url}/test/0000.parquet"
}

dataset = load_dataset("parquet", data_files=data_files)

print(dataset)

print("\nIntent alanının yapısı:")
print(dataset["train"].features["intent"])

print("\nİlk 3 örnek:")
for row in dataset["train"].select(range(3)):
    print("Metin:", row["utt"])
    print("Intent:", row["intent"])
    print("-" * 40)
