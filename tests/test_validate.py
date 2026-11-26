"""Tests for the dataset validator and the errors it must produce."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from floodllm.schema import DataFormatError
from floodllm.validate import load_dataset, validate_dataset
from tests.helpers import make_dataset, write_csv, write_jsonl


class ValidDatasetTest(unittest.TestCase):
    def test_demo_dataset_is_valid(self):
        demo = Path(__file__).resolve().parents[1] / "examples" / "demo"
        report = validate_dataset(demo)
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.stats["property_details.csv"]["rows"], 12)
        self.assertEqual(report.stats["relations.records"], 12)

    def test_loaded_dataset_exposes_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), n=3, labels=[[0, 1, 2, 3]] * 3)
            dataset = load_dataset(directory, require_relations=True)
            self.assertEqual(len(dataset), 3)
            first = dataset.ids[0]
            self.assertEqual(dataset.label_vector(first), [0, 1, 2, 3])
            self.assertEqual(dataset.history_vector(first), [1, 0, 1])
            self.assertEqual(dataset.split_of(first), "train")
            self.assertEqual(len(dataset.relation(first)["neighbors"]), 2)


class FailureTest(unittest.TestCase):
    def assertFailsWith(self, directory: Path, code: str):
        report = validate_dataset(directory)
        self.assertFalse(report.ok)
        codes = {issue.code for issue in report.errors}
        self.assertIn(code, codes, f"expected {code}, got {sorted(codes)}")
        with self.assertRaises(DataFormatError):
            report.raise_if_errors()
        return report

    def test_missing_required_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp))
            (directory / "his_flood.csv").unlink()
            self.assertFailsWith(directory, "missing_file")

    def test_missing_required_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp))
            write_csv(directory / "property_ground_truth.csv",
                      ["SEGPAR", "c_level", "r_level", "s_level"],
                      [[1000, 0, 0, 0]])
            self.assertFailsWith(directory, "missing_columns")

    def test_out_of_range_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), labels=[[0, 7, 0, 0]] * 4)
            self.assertFailsWith(directory, "bad_value")

    def test_duplicate_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), n=3)
            write_csv(directory / "property_details.csv",
                      ["SEGPAR", "ID_ML", "height", "longitude", "latitude"],
                      [[1000, 0, 5.0, 153.02, -27.47],
                       [1000, 1, 5.0, 153.02, -27.47],
                       [1002, 2, 5.0, 153.02, -27.47]])
            self.assertFailsWith(directory, "duplicate_key")

    def test_orphan_label_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), n=2)
            write_csv(directory / "property_ground_truth.csv",
                      ["SEGPAR", "ID_ML", "c_level", "r_level", "s_level", "o_level"],
                      [[1000, 0, 0, 0, 0, 0], [9999, 1, 0, 0, 0, 0]])
            self.assertFailsWith(directory, "unknown_key")

    def test_broken_relation_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), n=2)
            write_jsonl(directory / "spatial_relations.jsonl",
                        [{"SEGPAR": 1000, "neighbors": "not-a-list"}])
            self.assertFailsWith(directory, "bad_relation")

    def test_negative_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), n=2)
            write_jsonl(directory / "spatial_relations.jsonl", [{
                "SEGPAR": 1000,
                "neighbors": [1001],
                "coastline_distance_m": 100.0,
                "gullies": [{"asset_id": "G", "distance_m": -3}],
            }])
            self.assertFailsWith(directory, "bad_value")

    def test_required_relations_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = make_dataset(Path(tmp), relations=False)
            self.assertTrue(validate_dataset(directory).ok)
            report = validate_dataset(directory, require_relations=True)
            self.assertIn("missing_file", {i.code for i in report.errors})


if __name__ == "__main__":
    unittest.main()
