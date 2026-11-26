"""Rebuild the processed tables from the raw BCC exports.

This is the bridge between the public source layers and the format documented in
``docs/DATA_FORMAT.md``.  It reads the six CSV exports that were produced in
ArcGIS ("Table to Table" of the parcel joins plus the three historical flood
extents) and writes the three required tables:

    property_flood_levels.csv  ┐
    property_raster_coor.csv   ├─> property_details.csv, property_ground_truth.csv
    Historic_1974/2011/2022.csv┘   his_flood.csv

It does **not** produce ``spatial_relations.jsonl``: neighbours, the 100 m
infrastructure buffer and the coastline distance need the geometries, i.e.
geopandas/shapely and the shapefiles.  Run
``tools/build_spatial_relations.py`` for that file.

Usage::

    python tools/import_bcc_exports.py \
        --raw data/raw/brisbane_flood \
        --out data/processed

The output is validated at the end; a non-zero exit code means the exports were
inconsistent (e.g. a parcel missing from the raster-coordinate join).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Allow running as a plain script from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floodllm.io_utils import iter_dict_rows  # noqa: E402
from floodllm.schema import HISTORY_YEARS  # noqa: E402
from floodllm.validate import validate_dataset  # noqa: E402


def parse_id(raw: str) -> Optional[int]:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def parse_float(raw: str, default: float = 0.0) -> float:
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


def read_property_levels(path: Path) -> Dict[int, Dict[str, float]]:
    """``property_flood_levels.csv``: SEGPAR, RASTERVALU, c/r/s/o_level, SHAPE_*."""
    rows: Dict[int, Dict[str, float]] = {}
    for line_no, row in iter_dict_rows(path):
        parcel = parse_id(row.get("SEGPAR", ""))
        if parcel is None:
            raise ValueError(f"{path.name}:{line_no}: unparsable SEGPAR {row.get('SEGPAR')!r}")
        rows[parcel] = {
            "c_level": parse_float(row.get("c_level", "")),
            "r_level": parse_float(row.get("r_level", "")),
            "s_level": parse_float(row.get("s_level", "")),
            "o_level": parse_float(row.get("o_level", "")),
            # Kept as a fallback only: `height` comes from property_raster_coor.csv, and
            # this value is used when that column is empty.
            "height": parse_float(row.get("RASTERVALU", ""), float("nan")),
            "SHAPE_Leng": parse_float(row.get("SHAPE_Leng", "")),
            "SHAPE_Area": parse_float(row.get("SHAPE_Area", "")),
        }
    return rows


def read_raster_coordinates(path: Path) -> Dict[int, Tuple[float, float, float]]:
    """``property_raster_coor.csv``: centroid lon/lat and the sampled elevation."""
    rows: Dict[int, Tuple[float, float, float]] = {}
    for line_no, row in iter_dict_rows(path):
        parcel = parse_id(row.get("SEGPAR", ""))
        if parcel is None:
            raise ValueError(f"{path.name}:{line_no}: unparsable SEGPAR {row.get('SEGPAR')!r}")
        rows[parcel] = (
            parse_float(row.get("longitude", ""), float("nan")),
            parse_float(row.get("latitude", ""), float("nan")),
            parse_float(row.get("RASTERVALU", ""), float("nan")),
        )
    return rows


def read_ground_truth(path: Path) -> Dict[int, Tuple[int, int, int, int]]:
    """``property_ground_truth.csv`` produced by assign_labels.py (or any GIS join)."""
    rows: Dict[int, Tuple[int, int, int, int]] = {}
    for line_no, row in iter_dict_rows(path):
        parcel = parse_id(row.get("SEGPAR", ""))
        if parcel is None:
            raise ValueError(f"{path.name}:{line_no}: unparsable SEGPAR")
        try:
            rows[parcel] = (
                int(float(row["c_level"])), int(float(row["r_level"])),
                int(float(row["s_level"])), int(float(row["o_level"])),
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
    return rows


def read_history(path: Path) -> set:
    """A historical extent export: the set of SEGPAR it covers."""
    ids = set()
    for line_no, row in iter_dict_rows(path):
        parcel = parse_id(row.get("SEGPAR", ""))
        if parcel is not None:
            ids.add(parcel)
    return ids


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True,
                        help="directory holding the brisbane_flood exports")
    parser.add_argument("--out", type=Path, required=True, help="output processed dataset")
    parser.add_argument("--property-dir", default="property", help="sub-directory of the parcel exports")
    parser.add_argument("--history-dir", default="history", help="sub-directory of the flood extents")
    parser.add_argument("--ground-truth", type=Path, default=None,
                        help="use this property_ground_truth.csv instead of the level "
                             "columns of property_flood_levels.csv")
    parser.add_argument("--require-history", action="store_true", default=True)
    args = parser.parse_args(argv)

    raw, out = args.raw, args.out
    levels = read_property_levels(raw / args.property_dir / "property_flood_levels.csv")
    coords = read_raster_coordinates(raw / args.property_dir / "property_raster_coor.csv")
    history = {
        year: read_history(raw / args.history_dir / f"Historic_{year}.csv")
        for year in HISTORY_YEARS
    }
    ground_truth = read_ground_truth(args.ground_truth) if args.ground_truth else None
    if ground_truth is not None:
        missing = [p for p in levels if p not in ground_truth]
        if missing:
            print(f"error: {len(missing)} parcel(s) have no row in --ground-truth; "
                  f"first: {missing[:5]}", file=sys.stderr)
            return 1

    missing_coords = [p for p in levels if p not in coords]
    if missing_coords:
        print(f"error: {len(missing_coords)} parcel(s) have no raster-coordinate row; "
              f"first: {missing_coords[:5]}", file=sys.stderr)
        return 1

    details: List[Sequence[object]] = []
    truth: List[Sequence[object]] = []
    his: List[Sequence[object]] = []
    for index, parcel in enumerate(sorted(levels)):
        lon, lat, elevation = coords[parcel]
        record = levels[parcel]
        if elevation != elevation:  # NaN: fall back to the level export
            elevation = record["height"]
        details.append([parcel, index, elevation, lon, lat,
                        record["SHAPE_Leng"], record["SHAPE_Area"]])
        levels_row = ground_truth[parcel] if ground_truth is not None else (
            int(record["c_level"]), int(record["r_level"]),
            int(record["s_level"]), int(record["o_level"]),
        )
        truth.append([parcel, index, *levels_row])
        his.append([parcel, index, *[int(parcel in history[year]) for year in HISTORY_YEARS]])

    write_csv(out / "property_details.csv",
              ["SEGPAR", "ID_ML", "height", "longitude", "latitude", "SHAPE_Leng", "SHAPE_Area"],
              details)
    write_csv(out / "property_ground_truth.csv",
              ["SEGPAR", "ID_ML", "c_level", "r_level", "s_level", "o_level"], truth)
    write_csv(out / "his_flood.csv",
              ["SEGPAR", "ID_ML", *[f"{y}_flooded" for y in HISTORY_YEARS]], his)

    print(f"wrote {len(details)} parcels to {out}")
    print("note: spatial_relations.jsonl still has to be generated from the shapefiles "
          "(docs/DATA_FORMAT.md, section 5)")

    report = validate_dataset(out)
    print(report.summary())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
