"""Test helpers: build small datasets on disk."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional, Sequence


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def write_jsonl(path: Path, rows: Sequence[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def make_dataset(
    directory: Path,
    *,
    n: int = 4,
    labels: Optional[Sequence[Sequence[int]]] = None,
    history: Optional[Sequence[Sequence[int]]] = None,
    splits: Optional[Sequence[str]] = None,
    relations: bool = True,
    base_id: int = 1000,
) -> Path:
    """Create a minimal but valid processed dataset and return its directory."""
    labels = labels or [[0, 1, 0, 2]] * n
    history = history or [[1, 0, 1]] * n
    splits = splits or (["train"] * max(1, n - 1) + ["test"])

    details = []
    truth = []
    his = []
    for i in range(n):
        parcel = base_id + i
        details.append([parcel, i, 5.0 + i, 153.02 + 0.0001 * i, -27.47 - 0.0001 * i, 90.0, 600.0])
        truth.append([parcel, i, *labels[i]])
        his.append([parcel, i, *history[i]])
    write_csv(directory / "property_details.csv",
              ["SEGPAR", "ID_ML", "height", "longitude", "latitude", "SHAPE_Leng", "SHAPE_Area"],
              details)
    write_csv(directory / "property_ground_truth.csv",
              ["SEGPAR", "ID_ML", "c_level", "r_level", "s_level", "o_level"], truth)
    write_csv(directory / "his_flood.csv",
              ["SEGPAR", "ID_ML", "1974_flooded", "2011_flooded", "2022_flooded"], his)
    write_csv(directory / "splits.csv", ["SEGPAR", "split"],
              [[base_id + i, splits[i]] for i in range(n)])

    if relations:
        records = []
        for i in range(n):
            parcel = base_id + i
            neighbours = [base_id + (i + 1) % n, base_id + (i + 2) % n]
            records.append({
                "SEGPAR": parcel,
                "coastline_distance_m": 20000.0 + 10 * i,
                "neighbors": neighbours,
                "waterways": [{"name": "Creek", "start": [153.02, -27.47],
                               "end": [153.03, -27.46], "distance_m": 40.0 + i}],
                "gullies": [{"asset_id": f"G{i}", "longitude": 153.02, "latitude": -27.47,
                             "distance_m": 5.0 + i}],
                "pipes": [{"asset_id": f"P{i}", "pipe_type": "RCBC", "width": 300,
                           "start": [153.02, -27.47], "end": [153.021, -27.469],
                           "distance_m": 2.0 + i}],
            })
        write_jsonl(directory / "spatial_relations.jsonl", records)
    return directory
