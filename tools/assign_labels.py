"""Assign the council flood-risk labels to parcels from the Flood Awareness Maps.

This is the step that turns the four per-hazard risk layers into the supervision
signal (paper, Section 2.2.4, Eq. 6).  Rule, exactly as the paper states it:

* a parcel that intersects one or more risk polygons of a hazard takes the
  **highest** intersecting level;
* a parcel that intersects none takes level 0 (no exposure);
* "Low" (0.2 % AEP) and "Very Low" (0.05 % AEP) are merged into level 1;
* creek / river / storm tide therefore map ``High -> 3, Medium -> 2, Low -> 1,
  Very Low -> 1``; overland flow has no "Very Low" stratum.

The BCC layers carry the level in the ``FLOOD_RISK`` text field and the hazard in
``FLOOD_TYPE``; both names can be overridden.

Usage
-----
    python tools/assign_labels.py \
        --raw data/raw/brisbane_flood \
        --out data/processed/property_ground_truth.csv \
        --compare data/raw/brisbane_flood/property_GT.csv   # optional sanity check

    # 20,000-parcel trial run
    python tools/assign_labels.py --raw ... --out /tmp/gt.csv --limit 20000

Requires ``geopandas`` and the parcel/risk shapefiles.  The output is the
``property_ground_truth.csv`` described in ``docs/DATA_FORMAT.md``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

LEVELS = {
    "high": 3,
    "medium": 2,
    "low": 1,
    "very low": 1,
    "verylow": 1,
    "very_low": 1,
}

HAZARDS = ("creek", "river", "storm", "overland")


def _require_geo():
    try:
        import geopandas as gpd  # noqa: F401
        import pandas as pd  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "error: geopandas and pandas are required:\n"
            "    pip install geopandas"
        ) from exc
    import geopandas as gpd
    import pandas as pd

    return gpd, pd


def read_risk(path: Path, risk_field: str, combined_level: Optional[int], crs: str):
    gpd, _ = _require_geo()
    if not path.is_file():
        raise SystemExit(f"error: risk layer not found: {path}")
    gdf = gpd.read_file(path)
    if risk_field not in gdf.columns:
        raise SystemExit(f"error: {path.name} has no {risk_field!r}; columns: {list(gdf.columns)[:10]}")
    levels = []
    for value in gdf[risk_field].astype(str).str.strip().str.lower():
        if value == "combined":
            levels.append(combined_level)
        else:
            if value not in LEVELS:
                raise SystemExit(f"error: unknown risk value {value!r} in {path.name}")
            levels.append(LEVELS[value])
    gdf = gdf.assign(_level=levels)
    gdf = gdf[gdf["_level"].notna()][["_level", "geometry"]]
    return gdf.to_crs(crs)


def assign(raw: Path, out: Path, *, crs: str, risk_field: str, limit: int,
           combined_level: Optional[int], flood_dir: str, parcel_file: str,
           dry_run: bool) -> int:
    gpd, pd = _require_geo()

    parcels = gpd.read_file(raw / parcel_file)
    if "SEGPAR" not in parcels.columns:
        raise SystemExit(f"error: {parcel_file} has no SEGPAR column")
    parcels = parcels[["SEGPAR", "geometry"]].to_crs(crs)
    parcels = parcels[parcels.geometry.notna() & ~parcels.geometry.is_empty]
    parcels = parcels.drop_duplicates(subset="SEGPAR").reset_index(drop=True)
    if limit:
        parcels = parcels.iloc[:limit].reset_index(drop=True)

    table = pd.DataFrame({"SEGPAR": parcels["SEGPAR"].astype("int64")})
    for hazard in HAZARDS:
        path = raw / flood_dir / {
            "creek": "Creek/Creek.shp",
            "river": "River/River.shp",
            "storm": "Storm_Tide/Storm_Tide.shp",
            "overland": "Overland_Flow/Overland_Flow.shp",
        }[hazard]
        risk = read_risk(path, risk_field, combined_level, crs)
        joined = gpd.sjoin(
            parcels[["SEGPAR", "geometry"]],
            risk,
            how="inner",
            predicate="intersects",
        )
        highest = joined.groupby("SEGPAR")["_level"].max()
        table[hazard] = table["SEGPAR"].map(highest).fillna(0).astype("int8")
        counts = table[hazard].value_counts().sort_index().to_dict()
        print(f"  {hazard:9s}: {len(risk):8d} polygons -> labels {counts}", file=sys.stderr)

    table = table.rename(columns={"creek": "c_level", "river": "r_level",
                                  "storm": "s_level", "overland": "o_level"})
    table.insert(1, "ID_ML", range(len(table)))

    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {len(table)} labels to {out}")
    return 0


def compare(out: Path, reference: Path, limit: int) -> None:
    """Agreement with a reference ground-truth CSV (e.g. a previously built one)."""
    truth: Dict[int, List[int]] = {}
    with open(reference, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                truth[int(float(row["SEGPAR"]))] = [
                    int(float(row[column])) for column in
                    ("c_level", "r_level", "s_level", "o_level")
                ]
            except (KeyError, TypeError, ValueError):
                continue

    columns = ("c_level", "r_level", "s_level", "o_level")
    total = 0
    agree = [0, 0, 0, 0]
    both = 0
    with open(out, encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if limit and index >= limit:
                break
            parcel = int(float(row["SEGPAR"]))
            if parcel not in truth:
                continue
            total += 1
            predicted = [int(float(row[column])) for column in columns]
            both += 1
            for k, (p, t) in enumerate(zip(predicted, truth[parcel])):
                agree[k] += int(p == t)
    if not both:
        print("compare: no overlapping parcels", file=sys.stderr)
        return
    print(f"compare: {both} parcels compared")
    for k, column in enumerate(columns):
        print(f"  {column}: {agree[k] / both * 100:6.2f}% agreement")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/assign_labels.py",
        description="Spatial-join the four Flood Awareness Maps onto parcels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="destination property_ground_truth.csv")
    parser.add_argument("--parcels", default="property/property_flood_levels.shp")
    parser.add_argument("--flood-dir", default="flood_types")
    parser.add_argument("--risk-field", default="FLOOD_RISK")
    parser.add_argument("--crs", default="EPSG:28356")
    parser.add_argument("--limit", type=int, default=0, help="first N parcels only")
    parser.add_argument("--combined-level", type=int, default=None, choices=(0, 1, 2, 3),
                        help="level for the overland-flow 'Combined' stratum; default: ignore it")
    parser.add_argument("--compare", type=Path, default=None,
                        help="reference GT csv to report agreement against")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    code = assign(args.raw, args.out, crs=args.crs, risk_field=args.risk_field,
                  limit=args.limit, combined_level=args.combined_level,
                  flood_dir=args.flood_dir, parcel_file=args.parcels, dry_run=False)
    if args.compare:
        compare(args.out, args.compare, args.limit)
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
