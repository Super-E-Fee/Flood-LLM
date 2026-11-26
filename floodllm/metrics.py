"""Metrics used in the paper (Section 3.1) -- implemented without scikit-learn.

* **confusion matrix** -- rows are predicted classes, columns actual classes
  (Table 2 of the paper);
* **Accuracy** -- Eq. (39);
* **Level Accuracy (L.Acc)** -- one-vs-rest accuracy per class, Eq. (40);
* **valid output ratio / conditional accuracy** -- Table 4;
* **Affected Property Area (A.P.A.)** -- Table 5, needs the parcel area column.

All functions take plain sequences so they are easy to unit-test and do not
require numpy or pandas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence

from .schema import FLOOD_DISPLAY, FLOOD_TYPES, LEVEL_MAX, LEVEL_MIN

N_CLASSES = LEVEL_MAX - LEVEL_MIN + 1


@dataclass
class ConfusionMatrix:
    """``counts[predicted][actual]`` -- the layout of the paper's Table 2.

    ``Conf_ij`` counts samples whose actual class is ``j`` and predicted class is
    ``i``.
    """

    counts: List[List[int]] = field(
        default_factory=lambda: [[0] * N_CLASSES for _ in range(N_CLASSES)]
    )

    def add(self, actual: int, predicted: int) -> None:
        self.counts[int(predicted)][int(actual)] += 1

    @property
    def total(self) -> int:
        return sum(sum(row) for row in self.counts)

    @property
    def correct(self) -> int:
        return sum(self.counts[i][i] for i in range(N_CLASSES))

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else float("nan")

    def tp(self, c: int) -> int:
        return self.counts[c][c]

    def fp(self, c: int) -> int:
        return sum(self.counts[c][a] for a in range(N_CLASSES) if a != c)

    def fn(self, c: int) -> int:
        return sum(self.counts[p][c] for p in range(N_CLASSES) if p != c)

    def tn(self, c: int) -> int:
        return self.total - self.tp(c) - self.fp(c) - self.fn(c)

    def level_accuracy(self, c: int) -> float:
        """Eq. (40): one-vs-rest accuracy for class ``c``."""
        tp, fp, fn, tn = self.tp(c), self.fp(c), self.fn(c), self.tn(c)
        denominator = tp + fp + fn + tn
        return (tp + tn) / denominator if denominator else float("nan")

    def support(self, c: int) -> int:
        """Number of samples whose actual class is ``c``."""
        return sum(self.counts[p][c] for p in range(N_CLASSES))

    def predicted_support(self, c: int) -> int:
        """Number of samples predicted as ``c``."""
        return sum(self.counts[c])

    def as_table(self) -> List[List[str]]:
        header = ["", *[f"actual {a}" for a in range(N_CLASSES)], "pred total"]
        rows = []
        for predicted in range(N_CLASSES):
            row = [str(self.counts[predicted][a]) for a in range(N_CLASSES)]
            row.append(str(self.predicted_support(predicted)))
            rows.append([f"pred {predicted}"] + row)
        footer = ["actual total", *[str(self.support(a)) for a in range(N_CLASSES)], str(self.total)]
        return [header] + rows + [footer]


@dataclass
class FloodMetrics:
    flood: str
    confusion: ConfusionMatrix
    n_total: int = 0
    n_valid: int = 0

    @property
    def accuracy(self) -> float:
        return self.confusion.accuracy

    @property
    def valid_ratio(self) -> float:
        return self.n_valid / self.n_total if self.n_total else float("nan")

    @property
    def conditional_accuracy(self) -> float:
        """Accuracy restricted to samples whose output could be parsed (Table 4)."""
        return self.confusion.accuracy if self.confusion.total else float("nan")

    @property
    def presence_accuracy(self) -> float:
        """Flooded-vs-not accuracy (level > 0), the binary view used in Section 3.3."""
        if not self.confusion.total:
            return float("nan")
        hits = self.confusion.counts[0][0] + sum(
            self.confusion.counts[a][p]
            for a in range(1, N_CLASSES)
            for p in range(1, N_CLASSES)
        )
        return hits / self.confusion.total

    def level_accuracy(self, level: int) -> float:
        return self.confusion.level_accuracy(level)

    def to_dict(self) -> Dict[str, object]:
        return {
            "flood": self.flood,
            "n_total": self.n_total,
            "n_valid": self.n_valid,
            "valid_ratio": self.valid_ratio,
            "accuracy": self.accuracy,
            "conditional_accuracy": self.conditional_accuracy,
            "presence_accuracy": self.presence_accuracy,
            "level_accuracy": {
                str(level): self.level_accuracy(level) for level in range(N_CLASSES)
            },
            "support": {
                str(level): self.confusion.support(level) for level in range(N_CLASSES)
            },
            "confusion": self.confusion.counts,
        }


def evaluate_flood(
    flood: str,
    predictions: Sequence[Optional[Sequence[int]]],
    labels: Sequence[Sequence[int]],
    column: int,
) -> FloodMetrics:
    """Metrics for one flood type; ``column`` indexes the four-vector."""
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must have the same length")
    confusion = ConfusionMatrix()
    n_valid = 0
    for prediction, label in zip(predictions, labels):
        actual = int(label[column])
        if prediction is None:
            continue
        n_valid += 1
        confusion.add(actual, int(prediction[column]))
    return FloodMetrics(flood=flood, confusion=confusion, n_total=len(labels), n_valid=n_valid)


def evaluate_all(
    predictions: Sequence[Optional[Sequence[int]]],
    labels: Sequence[Sequence[int]],
) -> Dict[str, FloodMetrics]:
    out: Dict[str, FloodMetrics] = {}
    for index, flood in enumerate(FLOOD_TYPES):
        out[flood] = evaluate_flood(flood, predictions, labels, index)
    return out


def exact_match_rate(
    predictions: Sequence[Optional[Sequence[int]]],
    labels: Sequence[Sequence[int]],
) -> float:
    """Fraction of properties whose four levels are all correct (not in the paper, cheap to add)."""
    if not labels:
        return float("nan")
    hits = sum(1 for p, t in zip(predictions, labels) if p is not None and list(p) == list(t))
    return hits / len(labels)


def affected_property_area(
    predictions: Sequence[Optional[Sequence[int]]],
    areas: Sequence[float],
    column: int,
) -> Dict[int, float]:
    """A.P.A. in m^2 per risk level, as in Table 5.

    Predictions that cannot be parsed are counted under level ``-1`` so the total
    area always adds up.
    """
    totals: Dict[int, float] = {}
    for prediction, area in zip(predictions, areas):
        level = int(prediction[column]) if prediction is not None else -1
        totals[level] = totals.get(level, 0.0) + float(area)
    return dict(sorted(totals.items()))


def format_ratio(value: float, digits: int = 2) -> str:
    """Format a ratio, tolerating the NaN produced by an all-invalid run."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def format_markdown(results: Mapping[str, FloodMetrics]) -> str:
    """Paper-style summary table (accuracy, valid ratio, presence accuracy)."""
    lines = [
        "| flood type | n | valid | valid ratio | accuracy | presence acc. | "
        "L.Acc 0 | L.Acc 1 | L.Acc 2 | L.Acc 3 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for flood, metrics in results.items():
        levels = " | ".join(
            format_ratio(metrics.level_accuracy(level), 2).rstrip("%") for level in range(N_CLASSES)
        )
        lines.append(
            f"| {FLOOD_DISPLAY.get(flood, flood)} | {metrics.n_total} | {metrics.n_valid} | "
            f"{format_ratio(metrics.valid_ratio)} | {format_ratio(metrics.accuracy)} | "
            f"{format_ratio(metrics.presence_accuracy)} | {levels} |"
        )
    return "\n".join(lines)


__all__ = [
    "N_CLASSES", "ConfusionMatrix", "FloodMetrics", "evaluate_flood", "evaluate_all",
    "exact_match_rate", "affected_property_area", "format_markdown", "format_ratio",
]
