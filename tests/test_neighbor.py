"""Tests for the Div-max Neighbor Info Agent (paper Eq. 21-24)."""

from __future__ import annotations

import unittest

import numpy as np

from floodllm.neighbor import divmax_select, feature_embedding


class DivMaxTest(unittest.TestCase):
    def test_small_neighbourhood_is_kept_whole(self):
        vectors = {1: np.array([0.0, 0.0]), 2: np.array([1.0, 0.0])}
        selection = divmax_select([1, 2], vectors, k=8)
        self.assertEqual(selection.selected, [1, 2])
        self.assertEqual(selection.assignments, {})
        self.assertEqual(selection.method, "identity")

    def test_k_zero_drops_all_neighbours(self):
        vectors = {1: np.array([0.0]), 2: np.array([1.0])}
        selection = divmax_select([1, 2], vectors, k=0)
        self.assertEqual(selection.selected, [])
        self.assertEqual(selection.assignments, {})

    def test_outlier_is_selected(self):
        # 1 and 2 are nearly identical; 3 is far away.  A variance-maximising
        # pair must contain the outlier.
        vectors = {
            1: np.array([0.00, 0.00]),
            2: np.array([0.01, 0.00]),
            3: np.array([5.00, 5.00]),
        }
        selection = divmax_select([1, 2, 3], vectors, k=2)
        self.assertIn(3, selection.selected)
        self.assertEqual(len(selection.selected), 2)

    def test_remaining_neighbours_are_assigned_to_nearest_selected(self):
        vectors = {
            1: np.array([0.0, 0.0]),
            2: np.array([0.1, 0.0]),
            3: np.array([9.0, 9.0]),
        }
        selection = divmax_select([1, 2, 3], vectors, k=2)
        self.assertIn(3, selection.selected)
        remaining = [p for p in (1, 2) if p not in selection.selected]
        for parcel in remaining:
            representative = selection.assignments[parcel]
            distances = {p: float(((vectors[parcel] - vectors[p]) ** 2).sum())
                         for p in selection.selected}
            self.assertEqual(representative, min(distances, key=distances.get))

    def test_deterministic_tie_breaking(self):
        vectors = {p: np.array([float(p), 0.0]) for p in (5, 3, 9, 1)}
        first = divmax_select([5, 3, 9, 1], vectors, k=2)
        second = divmax_select([1, 3, 5, 9], vectors, k=2)
        self.assertEqual(first.selected, second.selected)

    def test_greedy_path_for_large_neighbourhoods(self):
        rng = np.random.default_rng(0)
        vectors = {i: rng.normal(size=4) for i in range(60)}
        selection = divmax_select(list(vectors), vectors, k=8, exact_limit=100)
        self.assertEqual(selection.method, "greedy")
        self.assertEqual(len(selection.selected), 8)
        self.assertEqual(len(set(selection.selected)), 8)


class FeatureEmbeddingTest(unittest.TestCase):
    def test_shape_and_scale(self):
        vector = feature_embedding(
            {"height": 100.0},
            [1, 0, 1],
            {"coastline_distance_m": 20000.0, "gullies": [{}], "pipes": [], "waterways": []},
        )
        self.assertEqual(vector.shape, (8,))
        self.assertTrue(np.all(np.isfinite(vector)))

    def test_missing_relation_is_supported(self):
        vector = feature_embedding({"height": 5.0}, [0, 0, 0], None)
        self.assertEqual(vector.shape, (8,))


if __name__ == "__main__":
    unittest.main()
