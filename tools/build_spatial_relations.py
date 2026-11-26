"""Build ``spatial_relations.jsonl`` from the raw BCC shapefiles.

This is the geometric half of the pre-processing: it answers the four spatial
questions the prompts need for every parcel, and writes them in the format
documented in ``docs/DATA_FORMAT.md`` section 5.

    parcel -> adjacent parcels          polygon intersects polygon (corner counts)
    parcel -> waterways within 100 m    distance(centroid, line) <= eta
    parcel -> gullies  within 100 m     distance(centroid, point) <= eta
    parcel -> pipes    within 100 m     distance(centroid, line) <= eta
    parcel -> coastline distance        min distance(centroid, coastline)

All measurements are made in a metric CRS (default EPSG:28356, MGA56) and the
coordinates written to the file are WGS84 ``[lon, lat]`` pairs.

Requirements
------------
    pip install geopandas shapely pyproj

``geopandas >= 0.12`` with ``shapely >= 2.0`` is assumed (it uses the ``predicate``
argument of ``GeoSeries.sindex.query``).

Usage
-----
    python tools/build_spatial_relations.py \
        --raw data/raw/brisbane_flood \
        --out data/processed/spatial_relations.jsonl \
        --buffer-m 100

    # smoke test on 2,000 parcels
    python tools/build_spatial_relations.py --raw ... --out /tmp/rel.jsonl --limit 2000

The input layout matches the BCC exports::

    <raw>/property/property_flood_levels.shp          # SEGPAR + polygon
    <raw>/waterway_drainage_lines/gully.shp           # ASSETID points
    <raw>/waterway_drainage_lines/pipe.shp            # ASSETID, PIPETYPE, WIDTH lines
    <raw>/waterway_drainage_lines/Waterway___Drainage_lines.shp   # NAME lines
    <raw>/coastline/coastline.shp                     # optional, feature_ty lines

Notes
-----
* The script is *not* covered by the offline test suite: it needs geopandas and
  the multi-hundred-megabyte shapefiles.  It is written against the public
  geopandas API and reports progress and a summary so mistakes are visible.
* Parcels whose centroid is farther than ``--buffer-m`` from every feature of a
  layer simply get an empty list, which is what the validator expects.
* ``--coastline`` may be omitted; the field is then written as ``null`` and the
  validator downgrades it to a warning.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_CRS = "EPSG:28356"
WGS84 = "EPSG:4326"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _require_geo():
    try:
        import geopandas as gpd  # noqa: F401
        from pyproj import Transformer  # noqa: F401
        from shapely.geometry import Point  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "error: geopandas, shapely and pyproj are required:\n"
            "    pip install geopandas shapely pyproj"
        ) from exc
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import Point

    return gpd, Transformer, Point


def read_layer(path: Path, columns: Sequence[str], crs: str):
    gpd, _, _ = _require_geo()
    if not path.is_file():
        return None
    gdf = gpd.read_file(path)
    missing = [c for c in columns if c not in gdf.columns]
    if missing:
        raise SystemExit(f"error: {path.name} has no column(s) {missing}; found {list(gdf.columns)[:10]}")
    gdf = gdf[[*columns, "geometry"]].to_crs(crs)
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)


def _endpoints(geom, transformer) -> Optional[Tuple[List[float], List[float]]]:
    """First and last vertex of a (multi)line, in WGS84."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "MultiLineString":
        parts = list(geom.geoms)
        if not parts:
            return None
        start, end = parts[0].coords[0], parts[-1].coords[-1]
    elif geom.geom_type == "LineString":
        start, end = geom.coords[0], geom.coords[-1]
    else:
        return None
    lon0, lat0 = transformer.transform(start[0], start[1])
    lon1, lat1 = transformer.transform(end[0], end[1])
    return [round(lon0, 6), round(lat0, 6)], [round(lon1, 6), round(lat1, 6)]


# --------------------------------------------------------------------------- #
# Spatial queries
# --------------------------------------------------------------------------- #


def neighbour_pairs(parcels, chunk_start: int, chunk_stop: int) -> Dict[int, List[int]]:
    """Adjacent parcel indices for positions ``chunk_start:chunk_stop``.

    ``query`` returns ``[position_in_chunk, position_in_tree]``, so the self check
    has to add ``chunk_start`` to the first one.
    """
    chunk = parcels.iloc[chunk_start:chunk_stop]
    pairs = parcels.sindex.query(chunk.geometry.values, predicate="intersects")
    adjacency: Dict[int, List[int]] = defaultdict(list)
    for local, other in zip(pairs[0], pairs[1]):
        if chunk_start + int(local) == int(other):
            continue  # a parcel is not its own neighbour
        adjacency[int(local)].append(int(other))
    return adjacency


def _nearest_centroid_distance(centroids, layer) -> List[Optional[float]]:
    """Distance from each centroid to its nearest feature of ``layer``, or ``None``."""
    result: List[Optional[float]] = [None] * len(centroids)
    if layer is None or len(layer) == 0 or len(centroids) == 0:
        return result
    try:
        pairs = layer.sindex.nearest(centroids.values, return_all=True)
    except Exception:  # geopandas without vectorised nearest: fall back to one query
        for local in range(len(centroids)):
            try:
                hit = layer.sindex.nearest(centroids.iloc[local], return_all=False)
                result[local] = float(centroids.iloc[local].distance(layer.geometry.iloc[int(hit[1][0])]))
            except Exception:
                pass
        return result
    for local, feature in zip(pairs[0], pairs[1]):
        try:
            result[int(local)] = float(
                centroids.iloc[int(local)].distance(layer.geometry.iloc[int(feature)])
            )
        except Exception:
            pass
    return result


def features_within(centroids, layer, radius: float) -> Dict[int, List[int]]:
    """Indices of ``layer`` features within ``radius`` metres of each centroid."""
    if layer is None or len(layer) == 0:
        return {}
    buffers = centroids.buffer(radius)
    pairs = layer.sindex.query(buffers.values, predicate="intersects")
    hits: Dict[int, List[int]] = defaultdict(list)
    for local, feature in zip(pairs[0], pairs[1]):
        hits[int(local)].append(int(feature))
    return hits


# --------------------------------------------------------------------------- #
# Record assembly
# --------------------------------------------------------------------------- #


def build(
    raw: Path,
    out: Path,
    *,
    buffer_m: float,
    crs: str,
    limit: int,
    chunk_size: int,
    property_rel: str,
    gully_rel: str,
    pipe_rel: str,
    waterway_rel: str,
    coastline_rel: Optional[str],
    quiet: bool,
) -> int:
    gpd, Transformer, _ = _require_geo()
    transformer = Transformer.from_crs(crs, WGS84, always_xy=True)

    property_path = raw / property_rel
    parcels = read_layer(property_path, ["SEGPAR"], crs)
    if parcels is None:
        raise SystemExit(f"error: {property_path} not found")
    parcels = parcels[parcels.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
    if limit:
        parcels = parcels.iloc[:limit].reset_index(drop=True)

    duplicates = parcels["SEGPAR"].duplicated().sum()
    if duplicates:
        raise SystemExit(f"error: {duplicates} duplicate SEGPAR value(s) in {property_path.name}")

    gullies = read_layer(raw / gully_rel, ["ASSETID"], crs)
    pipes = read_layer(raw / pipe_rel, ["ASSETID", "PIPETYPE", "WIDTH"], crs)
    waterways = read_layer(raw / waterway_rel, ["NAME"], crs)
    coastlines = read_layer(raw / coastline_rel, ["feature_ty"], crs) if coastline_rel else None

    out.parent.mkdir(parents=True, exist_ok=True)
    total = len(parcels)
    written = 0
    started = time.time()
    stats = {
        "parcels": total,
        "with_neighbours": 0,
        "neighbours": 0,
        "waterways": 0,
        "gullies": 0,
        "pipes": 0,
        "coastline_missing": 0,
    }

    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            chunk = parcels.iloc[start:stop]
            centroids = chunk.geometry.centroid

            adjacency = neighbour_pairs(parcels, start, stop)
            gully_hits = features_within(centroids, gullies, buffer_m)
            pipe_hits = features_within(centroids, pipes, buffer_m)
            waterway_hits = features_within(centroids, waterways, buffer_m)
            coast_distance = _nearest_centroid_distance(centroids, coastlines)

            for local in range(stop - start):
                index = start + local
                parcel_id = int(parcels.at[index, "SEGPAR"])
                centroid = centroids.iloc[local]

                neighbours = sorted({int(parcels.at[j, "SEGPAR"]) for j in adjacency.get(local, [])})
                stats["neighbours"] += len(neighbours)
                if neighbours:
                    stats["with_neighbours"] += 1

                def collect(layer, hits, kind: str) -> List[Dict[str, Any]]:
                    items = []
                    for feature_index in hits.get(local, []):
                        row = layer.iloc[feature_index]
                        distance = float(centroid.distance(row.geometry))
                        if not math.isfinite(distance) or distance > buffer_m:
                            continue
                        item: Dict[str, Any] = {"distance_m": round(distance, 1)}
                        if kind == "gully":
                            item["asset_id"] = str(row["ASSETID"])
                            point_lon, point_lat = transformer.transform(row.geometry.x, row.geometry.y)
                            item["longitude"] = round(point_lon, 6)
                            item["latitude"] = round(point_lat, 6)
                        elif kind == "pipe":
                            item["asset_id"] = str(row["ASSETID"])
                            item["pipe_type"] = str(row.get("PIPETYPE") or "")
                            try:
                                width = float(row["WIDTH"])
                            except (TypeError, ValueError):
                                width = None
                            item["width"] = width if width is not None and math.isfinite(width) else None
                            ends = _endpoints(row.geometry, transformer)
                            if ends:
                                item["start"], item["end"] = ends
                        else:  # waterway
                            item["name"] = str(row.get("NAME") or "")
                            ends = _endpoints(row.geometry, transformer)
                            if ends:
                                item["start"], item["end"] = ends
                        items.append(item)
                    items.sort(key=lambda d: d["distance_m"])
                    return items

                waterways_out = collect(waterways, waterway_hits, "waterway")
                gullies_out = collect(gullies, gully_hits, "gully")
                pipes_out = collect(pipes, pipe_hits, "pipe")
                stats["waterways"] += len(waterways_out)
                stats["gullies"] += len(gullies_out)
                stats["pipes"] += len(pipes_out)

                distance = coast_distance[local]
                if distance is None:
                    stats["coastline_missing"] += 1
                record = {
                    "SEGPAR": parcel_id,
                    "coastline_distance_m": None if distance is None else round(distance, 1),
                    "neighbors": neighbours,
                    "waterways": waterways_out,
                    "gullies": gullies_out,
                    "pipes": pipes_out,
                }
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                written += 1

            if not quiet:
                elapsed = time.time() - started
                rate = written / elapsed if elapsed else 0
                print(f"\r  {written}/{total} parcels ({rate:.0f}/s)", end="", file=sys.stderr)

    if not quiet:
        print("", file=sys.stderr)

    mean_neighbours = stats["neighbours"] / total if total else 0
    print(f"wrote {written} records to {out}")
    print(f"  parcels with >=1 neighbour : {stats['with_neighbours']} "
          f"({stats['with_neighbours'] / total * 100:.1f}%)" if total else "")
    print(f"  mean neighbours per parcel : {mean_neighbours:.2f}")
    print(f"  infrastructure hits        : {stats['waterways']} waterways, "
          f"{stats['gullies']} gullies, {stats['pipes']} pipes")
    if stats["coastline_missing"]:
        print(f"  parcels without coastline  : {stats['coastline_missing']}")
    print(f"  elapsed                    : {time.time() - started:.1f}s")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/build_spatial_relations.py",
        description="Compute spatial_relations.jsonl from the BCC shapefiles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--raw", type=Path, required=True,
                        help="directory with the brisbane_flood exports")
    parser.add_argument("--out", type=Path, required=True,
                        help="destination file (spatial_relations.jsonl)")
    parser.add_argument("--buffer-m", type=float, default=100.0,
                        help="retrieval threshold eta in metres (paper: 100)")
    parser.add_argument("--crs", default=DEFAULT_CRS,
                        help=f"metric CRS used for distances (default {DEFAULT_CRS})")
    parser.add_argument("--limit", type=int, default=0, help="only process the first N parcels")
    parser.add_argument("--chunk-size", type=int, default=5000,
                        help="parcels per spatial-index batch (memory/speed trade-off)")
    parser.add_argument("--property", default="property/property_flood_levels.shp")
    parser.add_argument("--gully", default="waterway_drainage_lines/gully.shp")
    parser.add_argument("--pipe", default="waterway_drainage_lines/pipe.shp")
    parser.add_argument("--waterway", default="waterway_drainage_lines/Waterway___Drainage_lines.shp")
    parser.add_argument("--coastline", default="coastline/coastline.shp",
                        help="optional; pass an empty string to skip")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return build(
        args.raw,
        args.out,
        buffer_m=args.buffer_m,
        crs=args.crs,
        limit=args.limit,
        chunk_size=args.chunk_size,
        property_rel=args.property,
        gully_rel=args.gully,
        pipe_rel=args.pipe,
        waterway_rel=args.waterway,
        coastline_rel=args.coastline or None,
        quiet=args.quiet,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
