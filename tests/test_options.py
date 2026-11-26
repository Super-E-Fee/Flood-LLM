"""Tests for the behaviour switches of the dataset builder and the agents."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from floodllm import dataset as dataset_mod
from floodllm.dataset import build_samples, resolve_splits
from floodllm.neighbor import build_neighborhood, divmax_select
from floodllm.validate import load_dataset
from tests.helpers import make_dataset, write_jsonl

import numpy as np


class SkipIsolatedTest(unittest.TestCase):
    """Algorithm 1 lines 10-13 skip parcels that have no neighbour."""

    def _dataset_with_one_isolated(self, directory: Path) -> Path:
        make_dataset(directory, n=4)
        records = []
        for line in (directory / "spatial_relations.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["SEGPAR"] == 1001:
                record["neighbors"] = []
            records.append(record)
        write_jsonl(directory / "spatial_relations.jsonl", records)
        return directory

    def test_train_split_skips_isolated_parcels(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = self._dataset_with_one_isolated(Path(tmp))
            data = load_dataset(directory, require_relations=True)
            parcels = [1000, 1001, 1002, 1003]
            kept = build_samples(data, parcels, k=2, skip_isolated=True)
            self.assertEqual([s["parcel"] for s in kept], [1000, 1002, 1003])

    def test_test_split_keeps_isolated_parcels(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = self._dataset_with_one_isolated(Path(tmp))
            data = load_dataset(directory, require_relations=True)
            kept = build_samples(data, [1001], k=2, skip_isolated=False)
            self.assertEqual(len(kept), 1)
            self.assertNotIn("neighboring properties", kept[0]["instruction"])


class NeighbourOrderTest(unittest.TestCase):
    """The default prompt order follows the parcel table (ascending id)."""

    def test_table_order_is_ascending(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_dataset(make_dataset(Path(tmp), n=5), require_relations=True)
            entries, _, _ = build_neighborhood(data, 1000, k=1, order="table")
            self.assertEqual([e["parcel"] for e in entries], sorted(e["parcel"] for e in entries))

    def test_invalid_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_dataset(make_dataset(Path(tmp), n=4), require_relations=True)
            with self.assertRaises(ValueError):
                build_neighborhood(data, 1000, k=1, order="random")


class DivMaxEnumerationTest(unittest.TestCase):
    """Eq. (21) is solved by enumerating subsets, not by a heuristic."""

    def test_enumeration_is_the_default(self):
        rng = np.random.default_rng(0)
        vectors = {i: rng.normal(size=6) for i in range(12)}
        selection = divmax_select(list(vectors), vectors, k=8)
        self.assertEqual(selection.method, "exact")
        self.assertEqual(len(selection.selected), 8)


class SplitDefaultTest(unittest.TestCase):
    """The default split is a random draw, not splits.csv."""

    def test_random_split_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_dataset(make_dataset(Path(tmp), n=10), require_relations=True)
            first = resolve_splits(data, mode="random", test_ratio=0.2, seed=7)
            second = resolve_splits(data, mode="random", test_ratio=0.2, seed=7)
            self.assertEqual(first, second)
            self.assertEqual(len(first["test"]), 2)


class TargetStyleTest(unittest.TestCase):
    """The reasoning span is never trained, so cot requires an explicit file."""

    def test_cot_without_reasoning_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = make_dataset(Path(tmp) / "data", n=4)
            code = dataset_mod.main([
                "--data-dir", str(data_dir),
                "--out-dir", str(Path(tmp) / "out"),
                "--style", "cot",
            ])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
