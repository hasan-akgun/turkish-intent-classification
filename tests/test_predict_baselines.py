"""Check the local inference API, including saved runs when available."""

import csv
import unittest

import numpy as np

from src.models.predict_baselines import CHECKPOINTS, ROOT, Baseline, load_model, predict, predict_batch


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.model = Baseline("fixture", ["z", "a"], lambda texts: np.tile([0.75, 0.25], (len(texts), 1)))

    def test_order_and_unscored_rows(self):
        ids = ["003", "002", "001"]
        rows = predict_batch(self.model, ["ışıkları aç", "  ", "alarm kur"], ids, batch_size=1)
        self.assertEqual([r["sample_id"] for r in rows], ids)
        self.assertEqual(rows[0], predict(self.model, "ışıkları aç", "003"))
        self.assertEqual(rows[0]["predicted_label"], "z")
        self.assertEqual(rows[0]["ood_score"], 0.25)
        self.assertIsNone(rows[0]["accepted"])
        self.assertEqual(rows[1]["status"], "invalid")
        self.assertIsNone(rows[1]["confidence"])
        self.assertEqual(rows[2]["status"], "ok")
        self.assertEqual(predict_batch(self.model, []), [])

    def test_bad_ids_and_batch_size(self):
        for ids in (["a", "a"], ["a"], ["a", " "]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                predict_batch(self.model, ["bir", "iki"], ids)
        with self.assertRaises(ValueError):
            predict_batch(self.model, ["bir"], batch_size=0)
        with self.assertRaises(TypeError):
            predict_batch(self.model, "bir")

    def test_local_validation_predictions(self):
        with (ROOT / "data/processed/validation.csv").open(encoding="utf-8", newline="") as file:
            samples = list(csv.DictReader(file))
        ids = [r["sample_id"] for r in samples]
        texts = [r["text"] for r in samples]
        for name, checkpoint in CHECKPOINTS.items():
            with self.subTest(model=name):
                reference = ROOT / "outputs/predictions" / f"{checkpoint.parent.name}_validation.csv"
                if not checkpoint.is_file() or not reference.is_file():
                    self.skipTest(f"Local artifacts unavailable for {name}")
                with reference.open(encoding="utf-8", newline="") as file:
                    expected = list(csv.DictReader(file))
                model = load_model(name)
                actual = predict_batch(model, texts, ids)
                self.assertEqual([r["sample_id"] for r in actual], ids)
                for row, saved in zip(actual, expected, strict=True):
                    self.assertEqual(row["sample_id"], saved["sample_id"])
                    self.assertEqual(row["predicted_label"], saved["predicted_label"])
                    self.assertAlmostEqual(row["confidence"], float(saved["confidence"]), delta=1e-5)
                    self.assertAlmostEqual(row["ood_score"], 1 - row["confidence"])
                single = predict(model, texts[0], ids[0])
                self.assertEqual(single["predicted_label"], actual[0]["predicted_label"])
                self.assertAlmostEqual(single["confidence"], actual[0]["confidence"], delta=1e-5)
