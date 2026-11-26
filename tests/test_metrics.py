"""Tests for the paper metrics (Table 2, Eq. 39-40, Table 4/5)."""

from __future__ import annotations

import unittest

from floodllm.metrics import (
    ConfusionMatrix,
    affected_property_area,
    evaluate_all,
    exact_match_rate,
)


class ConfusionMatrixTest(unittest.TestCase):
    def test_layout_matches_table_2(self):
        matrix = ConfusionMatrix()
        matrix.add(actual=0, predicted=0)
        matrix.add(actual=0, predicted=1)
        matrix.add(actual=1, predicted=1)
        matrix.add(actual=1, predicted=1)
        self.assertEqual(matrix.counts[0][0], 1)  # predicted 0, actual 0
        self.assertEqual(matrix.counts[1][0], 1)  # predicted 1, actual 0
        self.assertEqual(matrix.counts[1][1], 2)  # predicted 1, actual 1
        self.assertEqual(matrix.total, 4)
        self.assertAlmostEqual(matrix.accuracy, 0.75)

    def test_one_vs_rest_accuracy(self):
        matrix = ConfusionMatrix()
        for actual, predicted in [(0, 0), (0, 1), (0, 2), (0, 3)]:
            matrix.add(actual, predicted)
        # class 0: TP=1, FP=0, FN=3, TN=0 -> (1+0)/4
        self.assertAlmostEqual(matrix.level_accuracy(0), 0.25)
        self.assertEqual(matrix.tp(0), 1)
        self.assertEqual(matrix.fp(0), 0)
        self.assertEqual(matrix.fn(0), 3)
        self.assertEqual(matrix.tn(0), 0)
        self.assertEqual(matrix.support(0), 4)
        self.assertEqual(matrix.predicted_support(1), 1)

    def test_as_table_has_totals(self):
        matrix = ConfusionMatrix()
        matrix.add(0, 0)
        table = matrix.as_table()
        self.assertEqual(table[0][0], "")
        self.assertEqual(table[-1][0], "actual total")


class EvaluationTest(unittest.TestCase):
    def test_perfect_prediction(self):
        labels = [[0, 1, 2, 3], [1, 1, 1, 1]]
        results = evaluate_all(labels, labels)
        for metrics in results.values():
            self.assertAlmostEqual(metrics.accuracy, 1.0)
            self.assertAlmostEqual(metrics.valid_ratio, 1.0)

    def test_invalid_outputs_do_not_count_as_wrong(self):
        labels = [[0, 0, 0, 0], [1, 1, 1, 1]]
        predictions = [None, [1, 1, 1, 1]]
        results = evaluate_all(predictions, labels)
        creek = results["creek"]
        self.assertEqual(creek.n_total, 2)
        self.assertEqual(creek.n_valid, 1)
        self.assertAlmostEqual(creek.valid_ratio, 0.5)
        self.assertAlmostEqual(creek.conditional_accuracy, 1.0)

    def test_exact_match_rate(self):
        labels = [[0, 0, 0, 0], [1, 1, 1, 1]]
        predictions = [[0, 0, 0, 0], [1, 1, 1, 0]]
        self.assertAlmostEqual(exact_match_rate(predictions, labels), 0.5)


class AreaTest(unittest.TestCase):
    def test_affected_area_sums_to_total(self):
        predictions = [[0, 3, 0, 0], None]
        areas = [100.0, 400.0]
        result = affected_property_area(predictions, areas, column=1)
        self.assertEqual(result[3], 100.0)
        self.assertEqual(result[-1], 400.0)  # unparseable output
        self.assertAlmostEqual(sum(result.values()), 500.0)


if __name__ == "__main__":
    unittest.main()
