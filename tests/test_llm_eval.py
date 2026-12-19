import unittest

import pandas as pd

import json
import tempfile
from pathlib import Path

from src.benchmark.adapters import _count_neural_parameters
from src.llm.evaluate_llm import INVALID_PLACEHOLDER, compute_metrics, parse_response
import argparse

from src.llm import manual_eval
from src.llm.manual_eval import parse_answers
from src.llm.prompts import ALL_LABELS, build_system_prompt, select_few_shot


class ParseResponseTest(unittest.TestCase):
    def test_valid_label(self):
        self.assertEqual(parse_response('{"intent": "alarm_set"}', False), ("alarm_set", "ok"))

    def test_json_inside_text(self):
        self.assertEqual(parse_response('Sure: {"intent": "weather_query"} done', False), ("weather_query", "ok"))

    def test_unknown_only_when_allowed(self):
        self.assertEqual(parse_response('{"intent": "UNKNOWN"}', True), ("UNKNOWN", "ok"))
        self.assertEqual(parse_response('{"intent": "UNKNOWN"}', False), ("UNKNOWN", "invalid"))

    def test_invalid_cases(self):
        for raw in (None, "no json", '{"intent": "made_up"}', '{"intent": 3}', "[]"):
            self.assertEqual(parse_response(raw, False)[1], "invalid", raw)


class MetricsTest(unittest.TestCase):
    def test_failures_count_as_incorrect(self):
        frame = pd.DataFrame({
            "label": ["alarm_set", "alarm_set", "weather_query", "weather_query"],
            "predicted_label": ["alarm_set", None, "weather_query", "UNKNOWN"],
            "status": ["ok", "error", "ok", "ok"],
        })
        metrics = compute_metrics(frame, True)
        self.assertEqual(metrics["attempted"], 4)
        self.assertAlmostEqual(metrics["accuracy_failures_incorrect"], 0.5)
        self.assertAlmostEqual(metrics["coverage"], 0.75)
        self.assertEqual(metrics["unknown_decisions"], 1)
        self.assertNotIn(INVALID_PLACEHOLDER, ALL_LABELS)


class PromptTest(unittest.TestCase):
    def test_few_shot_from_train_only_and_fixed(self):
        first, second = select_few_shot(1, 42), select_few_shot(1, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 60)
        self.assertTrue(all(item["sample_id"].startswith("train_") for item in first))

    def test_prompt_lists_all_labels_and_unknown_switch(self):
        id_only, with_unknown = build_system_prompt(False), build_system_prompt(True)
        self.assertTrue(all(label in id_only for label in ALL_LABELS))
        self.assertNotIn("UNKNOWN", id_only)
        self.assertIn("UNKNOWN", with_unknown)


class ManualAnswersTest(unittest.TestCase):
    def test_parses_fenced_and_noisy_text(self):
        text = '```\n{"sample_id": "validation_1", "intent": "alarm_set"}\nnoise\n{"sample_id": "validation_2", "intent": "x"}\n```'
        answers = parse_answers(text)
        self.assertEqual(set(answers), {"validation_1", "validation_2"})

    def test_duplicates_are_kept_for_conflict_detection(self):
        text = '{"sample_id": "a", "intent": "alarm_set"}\n{"sample_id": "a", "intent": "alarm_query"}'
        self.assertEqual(len(parse_answers(text)["a"]), 2)


class NeuralParameterCountTest(unittest.TestCase):
    def test_reads_parameters_key_of_member1_summary(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "summary.json").write_text(json.dumps({"parameters": 329340}), encoding="utf-8")
            self.assertEqual(_count_neural_parameters(Path(d) / "best.pt"), 329340)

class ManualScoreUnknownTest(unittest.TestCase):
    def test_valid_only_excludes_unknown_but_all_keeps_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = Path(tmp) / "rows.csv"
            rows.write_text("sample_id,text\na,x\nb,y\n", encoding="utf-8")
            answers = Path(tmp) / "answers.txt"
            answers.write_text('{"sample_id": "a", "intent": "alarm_set"}\n{"sample_id": "b", "intent": "UNKNOWN"}\n', encoding="utf-8")
            args = argparse.Namespace(split="validation", n=10, seed=42, mode="zero-shot", allow_unknown=True, input_csv=str(rows),
                                      responses=[str(answers)], run_name="t", model_version="m", run_date="d")
            old = manual_eval.OUTPUT_DIR
            manual_eval.OUTPUT_DIR = Path(tmp) / "out"
            try:
                manual_eval.score(args)
            finally:
                manual_eval.OUTPUT_DIR = old
            out = Path(tmp) / "out" / "t"
            valid = pd.read_csv(out / "validation_predictions_valid_only.csv")
            self.assertEqual(valid["predicted_label"].tolist(), ["alarm_set"])
            allp = pd.read_csv(out / "validation_predictions_all.csv")
            self.assertEqual(allp["predicted_label"].tolist(), ["alarm_set", "UNKNOWN"])
            self.assertEqual(allp["status"].tolist(), ["ok", "ok"])
            self.assertIn("full validation split", json.loads((out / "validation_summary.json").read_text(encoding="utf-8"))["subset"])


if __name__ == "__main__":
    unittest.main()
