"""Verify the selected baseline checkpoint hashes and label mapping before evaluation."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def label_mapping_sha256(path):
    """Hash identical UTF-8 files consistently across LF and CRLF checkouts."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_manifest():
    manifest = json.loads((ROOT / "results/baselines/checkpoint_manifest.json").read_text(encoding="utf-8"))
    mapping = manifest["label_mapping"]
    if label_mapping_sha256(ROOT / mapping["path"]) != mapping["sha256_lf"]:
        raise ValueError("Label mapping checksum mismatch.")
    print("Label mapping verified (line endings normalized to LF).")

    for model in manifest["models"]:
        with (ROOT / model["checkpoint"]).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != model["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {model['model']}.")
        print(f"{model['model']}: checkpoint verified.")


if __name__ == "__main__":
    verify_manifest()
