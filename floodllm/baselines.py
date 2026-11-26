"""Classical baselines of the paper (Table 3): SVM, Random Forest, MLP.

These models see the *same* split and the same property-level tabular features
as the LLM pipeline:

    latitude, longitude, height, gullies, pipes, coast_dist,
    flood_1974, flood_2011, flood_2022

They are trained independently for each flood type (four 4-class classifiers),
which is how the paper reports per-flood accuracies.

The GCN baseline is **not** included: it needs a graph stack (torch /
torch-geometric) that would make the repository heavy for a feature that is not
part of the contribution.  ``docs/REPRODUCTION.md`` records this gap explicitly.

Requires ``scikit-learn`` (``pip install -r requirements-baselines.txt``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .metrics import ConfusionMatrix
from .schema import FLOOD_DISPLAY, FLOOD_TYPES
from .validate import Dataset, load_dataset

FEATURE_NAMES = (
    "latitude", "longitude", "height", "gullies", "pipes", "coast_dist",
    "flood_1974", "flood_2011", "flood_2022",
)


def build_features(dataset: Dataset, parcels: Sequence[int]) -> Tuple[List[List[float]], List[List[int]]]:
    """Tabular feature matrix and four-level label matrix for *parcels*."""
    features: List[List[float]] = []
    labels: List[List[int]] = []
    for parcel in parcels:
        detail = dataset.details[parcel]
        relation = dataset.relation(parcel) or {}
        history = dataset.history_vector(parcel)
        label = dataset.label_vector(parcel)
        if label is None:
            continue
        features.append([
            float(detail.get("latitude") or 0.0),
            float(detail.get("longitude") or 0.0),
            float(detail.get("height") or 0.0),
            float(len(relation.get("gullies") or [])),
            float(len(relation.get("pipes") or [])),
            float(relation.get("coastline_distance_m") or 0.0),
            float(history[0]),
            float(history[1]),
            float(history[2]),
        ])
        labels.append(label)
    return features, labels


def _make_model(name: str, seed: int):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=seed),
        )
    raise ValueError(f"unknown model {name!r}")


def run(data_dir: Path, model_name: str, *, split: str = "test", seed: int = 42) -> Dict[str, Any]:
    dataset = load_dataset(data_dir)
    train_ids = [p for p in dataset.ids if dataset.split_of(p) == "train"]
    eval_ids = [p for p in dataset.ids if dataset.split_of(p) == split]
    if not train_ids or not eval_ids:
        raise ValueError("need a splits.csv with train rows and rows for the evaluated split")

    x_train, y_train = build_features(dataset, train_ids)
    x_eval, y_eval = build_features(dataset, eval_ids)

    results: Dict[str, Any] = {"model": model_name, "split": split, "features": list(FEATURE_NAMES)}
    for index, flood in enumerate(FLOOD_TYPES):
        model = _make_model(model_name, seed)
        model.fit(x_train, [row[index] for row in y_train])
        predicted = model.predict(x_eval)
        confusion = ConfusionMatrix()
        for actual, prediction in zip((row[index] for row in y_eval), predicted):
            confusion.add(int(actual), int(prediction))
        results[flood] = {
            "accuracy": confusion.accuracy,
            "confusion": confusion.counts,
            "level_accuracy": [confusion.level_accuracy(c) for c in range(4)],
        }
        print(f"{FLOOD_DISPLAY[flood]:20s} accuracy = {confusion.accuracy * 100:.2f}%")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m floodllm.baselines",
        description="Train SVM / RandomForest / MLP baselines on the tabular property features.",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("svm", "rf", "mlp"), default="rf")
    parser.add_argument("--split", default="test", choices=("test", "val"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("outputs/baselines.json"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run(args.data_dir, args.model, split=args.split, seed=args.seed)
    except ImportError:
        print("error: scikit-learn is required (pip install -r requirements-baselines.txt)",
              file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
