"""End-to-end tests: build LLaMA-Factory files from the demo dataset and score them."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from floodllm.dataset import build_samples, resolve_splits
from floodllm.evaluate import load_predictions
from floodllm.metrics import evaluate_all
from floodllm.prompt import extract_levels
from floodllm.validate import load_dataset
from tests.helpers import make_dataset, write_jsonl

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


class BuildTest(unittest.TestCase):
    def test_demo_build_produces_contract_compliant_samples(self):
        dataset = load_dataset(DEMO, require_relations=True)
        splits = resolve_splits(dataset, mode="file")
        samples = build_samples(dataset, splits["train"], k=2)

        self.assertEqual(len(samples), len(splits["train"]))
        for sample in samples:
            self.assertIn("$[creek_risk, river_risk, stormtide_risk, overland_risk]$",
                          sample["instruction"])
            self.assertIn("<context>", sample["instruction"])
            self.assertEqual(len(extract_levels(sample["output"])), 4)
            self.assertTrue(sample["instruction"].endswith("</context>"))

    def test_k_zero_removes_neighbour_section(self):
        dataset = load_dataset(DEMO, require_relations=True)
        sample = build_samples(dataset, [90012000], k=0)[0]
        self.assertNotIn("neighboring properties", sample["instruction"])
        self.assertIn("the target property profile", sample["instruction"])

    def test_summarised_neighbours_appear_when_k_is_small(self):
        dataset = load_dataset(DEMO, require_relations=True)
        sample = build_samples(dataset, [90012000], k=1)[0]
        self.assertIn("is similar to neighbor property", sample["instruction"])

    def test_random_split_reproduces_legacy_ratio(self):
        dataset = load_dataset(DEMO, require_relations=True)
        splits = resolve_splits(dataset, mode="random", test_ratio=0.25, seed=1)
        self.assertEqual(len(splits["train"]) + len(splits["test"]), 12)
        self.assertEqual(len(splits["test"]), 3)

    def test_cot_style_without_reasoning_falls_back_to_answer(self):
        dataset = load_dataset(DEMO, require_relations=True)
        sample = build_samples(dataset, [90012000], k=1, style="cot")[0]
        self.assertTrue(sample["output"].startswith("$["))


class EvaluateTest(unittest.TestCase):
    def test_predictions_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), n=3, labels=[[0, 1, 2, 3]] * 3)
            predictions = directory / "predictions.jsonl"
            write_jsonl(predictions, [
                {"prompt": "p", "predict": "$[0, 1, 2, 3]$", "label": "$[0, 1, 2, 3]$"},
                {"prompt": "p", "predict": "Final Output: $[0, 1, 2, 0]$", "label": "$[0, 1, 2, 3]$"},
                {"prompt": "p", "predict": "no idea", "label": "$[0, 1, 2, 3]$"},
            ])
            parsed, labels, parcels = load_predictions(predictions)
            self.assertEqual(parsed[0], [0, 1, 2, 3])
            self.assertIsNone(parsed[2])
            results = evaluate_all(parsed, labels)
            self.assertAlmostEqual(results["creek"].accuracy, 1.0)
            self.assertAlmostEqual(results["overland"].accuracy, 0.5)
            self.assertAlmostEqual(results["overland"].valid_ratio, 2 / 3)

    def test_missing_label_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            write_jsonl(path, [{"predict": "$[0, 0, 0, 0]$"}])
            with self.assertRaises(ValueError):
                load_predictions(path)


if __name__ == "__main__":
    unittest.main()
