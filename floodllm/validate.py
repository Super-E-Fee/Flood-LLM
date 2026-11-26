"""Validate a processed Flood-LLM dataset against the documented format.

Every loader in this package calls :func:`validate_dataset` (or the ``load_*``
helpers below) before using a file, so a malformed dataset fails loudly with a
file/line/field pointer instead of producing silently broken prompts.

Typical use::

    python -m floodllm.validate --data-dir data/processed
    python -m floodllm.validate --data-dir data/processed --strict --json report.json

Programmatic use::

    from floodllm.validate import validate_dataset
    report = validate_dataset("data/processed")
    report.raise_if_errors()
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import schema
from .io_utils import (
    CsvFormatError,
    file_digest,
    iter_dict_rows,
    read_header,
    read_jsonl,
)
from .schema import (
    BRISBANE_BBOX,
    FLOOD_TYPES,
    GROUND_TRUTH_FILE,
    HISTORY_FILE,
    Issue,
    LEVEL_COLUMN,
    LEVEL_MAX,
    LEVEL_MIN,
    MAX_COASTLINE_DISTANCE_M,
    PROPERTY_FILE,
    RELATIONS_FILE,
    SPLITS_FILE,
    DataFormatError,
    DatasetSpec,
    FileSpec,
    FILES,
)

# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class ValidationReport:
    data_dir: Path
    errors: List[Issue] = field(default_factory=list)
    warnings: List[Issue] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    digests: Dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_errors(self) -> None:
        if self.errors:
            raise DataFormatError(self.errors, headline=f"invalid dataset at {self.data_dir}")

    def add(self, issue: Issue, *, fatal: bool = True) -> None:
        (self.errors if fatal else self.warnings).append(issue)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "data_dir": str(self.data_dir),
            "ok": self.ok,
            "errors": [vars(i) for i in self.errors],
            "warnings": [vars(i) for i in self.warnings],
            "stats": self.stats,
            "sha256": self.digests,
        }

    def summary(self) -> str:
        status = "OK" if self.ok else f"FAILED ({len(self.errors)} error(s))"
        lines = [f"dataset : {self.data_dir}", f"status  : {status}"]
        for name, value in self.stats.items():
            if isinstance(value, dict):
                inner = ", ".join(f"{k}={v}" for k, v in value.items())
                lines.append(f"  {name}: {inner}")
            else:
                lines.append(f"  {name}: {value}")
        for warning in self.warnings[:10]:
            lines.append(f"  warning: {warning}")
        if len(self.warnings) > 10:
            lines.append(f"  warning: ... and {len(self.warnings) - 10} more")
        for error in self.errors[:20]:
            lines.append(f"  error: {error}")
        if len(self.errors) > 20:
            lines.append(f"  error: ... and {len(self.errors) - 20} more")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Per-file validation
# --------------------------------------------------------------------------- #


class _Budget:
    """Stop collecting after ``max_errors`` so a broken file cannot flood the log."""

    def __init__(self, report: ValidationReport, max_errors: int = 200):
        self.report = report
        self.max_errors = max_errors
        self.count = 0
        self.truncated = False

    def error(self, code: str, message: str, file: str = "", line: int = 0, field: str = "") -> None:
        if self.count >= self.max_errors:
            self.truncated = True
            return
        self.count += 1
        self.report.add(Issue(code, message, file=file, line=line, field=field), fatal=True)

    def warn(self, code: str, message: str, file: str = "", line: int = 0, field: str = "") -> None:
        if len(self.report.warnings) >= 50:
            return
        self.report.add(Issue(code, message, file=file, line=line, field=field), fatal=False)


def _check_header(
    spec: FileSpec,
    path: Path,
    budget: _Budget,
) -> Optional[List[str]]:
    header = read_header(path)
    if not header:
        budget.error("empty_file", "file is empty", file=path.name)
        return None

    seen: Dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    for name, count in seen.items():
        if count > 1:
            budget.error("duplicate_column", f"column {name!r} appears {count} times",
                         file=path.name, field=name)

    missing = [c for c in spec.required_columns if c not in header]
    if missing:
        budget.error(
            "missing_columns",
            "required column(s) missing: " + ", ".join(missing),
            file=path.name,
        )
        return header

    unknown = [h for h in header if spec.column(h) is None]
    if unknown:
        budget.warn("unknown_columns", "ignored column(s): " + ", ".join(unknown), file=path.name)
    return header


def _read_table(
    spec: FileSpec,
    path: Path,
    budget: _Budget,
) -> Tuple[Dict[int, Dict[str, Any]], int]:
    """Validate one CSV; return ``({key: parsed_row}, n_rows)``."""
    rows: Dict[int, Dict[str, Any]] = {}
    header = _check_header(spec, path, budget)
    if header is None:
        return rows, 0

    key_col = spec.key
    key_is_present = spec.column(key_col) is not None and key_col in header
    duplicates_reported = 0
    n_rows = 0

    try:
        for line_no, raw in iter_dict_rows(path, expected_header=header):
            n_rows += 1
            parsed: Dict[str, Any] = {}
            for col in spec.columns:
                if col.name not in raw:
                    continue
                value, message = col.check(raw[col.name])
                if message is not None:
                    budget.error("bad_value", message, file=path.name,
                                 line=line_no, field=col.name)
                else:
                    parsed[col.name] = value

            if not key_is_present or parsed.get(key_col) is None:
                continue
            key = int(parsed[key_col])

            if key in rows:
                duplicates_reported += 1
                if duplicates_reported <= 5:
                    budget.error("duplicate_key", f"duplicate {key_col}={key}",
                                 file=path.name, line=line_no, field=key_col)
                continue
            rows[key] = parsed
    except CsvFormatError as exc:
        budget.error("malformed_csv", str(exc), file=path.name)

    if duplicates_reported > 5:
        budget.warn("duplicate_keys_truncated",
                    f"{duplicates_reported} duplicate keys in total", file=path.name)

    return rows, n_rows


# --------------------------------------------------------------------------- #
# Relations (JSONL)
# --------------------------------------------------------------------------- #


def _check_lonlat(value: Any, where: str, budget: _Budget, file: str, line: int) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        budget.error("bad_coordinate", f"{where}: expected [lon, lat]", file=file, line=line)
        return False
    try:
        lon, lat = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        budget.error("bad_coordinate", f"{where}: coordinates are not numeric", file=file, line=line)
        return False
    lo0, la0, lo1, la1 = BRISBANE_BBOX
    if not (lo0 <= lon <= lo1 and la0 <= lat <= la1):
        budget.warn("coordinate_out_of_bbox", f"{where}: ({lon}, {lat}) outside Brisbane bbox",
                    file=file, line=line)
    return True


def _read_relations(path: Path, budget: _Budget) -> Dict[int, Dict[str, Any]]:
    relations: Dict[int, Dict[str, Any]] = {}
    file = path.name
    n = 0
    try:
        for line_no, obj in read_jsonl(path):
            n += 1
            if not isinstance(obj, dict):
                budget.error("bad_relation", "record must be a JSON object", file=file, line=line_no)
                continue
            try:
                key = int(obj.get("SEGPAR"))
            except (TypeError, ValueError):
                budget.error("bad_key", "missing or non-integer 'SEGPAR'", file=file, line=line_no)
                continue
            if key in relations:
                budget.error("duplicate_key", f"duplicate SEGPAR={key}", file=file, line=line_no)
                continue

            neighbours = obj.get("neighbors", [])
            if not isinstance(neighbours, list):
                budget.error("bad_relation", "'neighbors' must be a list", file=file, line=line_no)
                neighbours = []
            clean_neighbours: List[int] = []
            for idx, item in enumerate(neighbours):
                try:
                    neighbour = int(item)
                except (TypeError, ValueError):
                    budget.error("bad_neighbor", f"neighbors[{idx}] is not an integer",
                                 file=file, line=line_no)
                    continue
                if neighbour == key:
                    budget.error("self_neighbor", "a parcel cannot be its own neighbour",
                                 file=file, line=line_no)
                    continue
                clean_neighbours.append(neighbour)

            coast = obj.get("coastline_distance_m")
            if coast is None:
                budget.warn("missing_coastline", "no 'coastline_distance_m'", file=file, line=line_no)
                coast_value: Optional[float] = None
            else:
                try:
                    coast_value = float(coast)
                except (TypeError, ValueError):
                    budget.error("bad_value", "'coastline_distance_m' is not numeric",
                                 file=file, line=line_no, field="coastline_distance_m")
                    coast_value = None
                else:
                    if not (0.0 <= coast_value <= MAX_COASTLINE_DISTANCE_M):
                        budget.error(
                            "bad_value",
                            f"'coastline_distance_m' out of range [0, {MAX_COASTLINE_DISTANCE_M:g}]: {coast_value}",
                            file=file, line=line_no, field="coastline_distance_m")

            infra: Dict[str, Any] = {}
            for kind, id_key in (("waterways", "name"), ("gullies", "asset_id"), ("pipes", "asset_id")):
                items = obj.get(kind, [])
                if not isinstance(items, list):
                    budget.error("bad_relation", f"'{kind}' must be a list", file=file, line=line_no)
                    items = []
                kept: List[Dict[str, Any]] = []
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        budget.error("bad_relation", f"{kind}[{idx}] must be an object",
                                     file=file, line=line_no)
                        continue
                    distance = item.get("distance_m")
                    try:
                        distance = float(distance)
                    except (TypeError, ValueError):
                        budget.error("bad_value", f"{kind}[{idx}].distance_m missing/not numeric",
                                     file=file, line=line_no)
                        continue
                    if distance < 0:
                        budget.error("bad_value", f"{kind}[{idx}].distance_m < 0",
                                     file=file, line=line_no)
                        continue
                    if id_key not in item:
                        budget.warn("missing_metadata", f"{kind}[{idx}] has no {id_key!r}",
                                    file=file, line=line_no)
                    for coord_key in ("start", "end"):
                        if coord_key in item:
                            _check_lonlat(item[coord_key], f"{kind}[{idx}].{coord_key}",
                                          budget, file, line_no)
                    kept.append(dict(item, distance_m=distance))
                kept.sort(key=lambda d: (d["distance_m"], str(d.get(id_key, ""))))
                infra[kind] = kept

            relations[key] = {
                "SEGPAR": key,
                "neighbors": clean_neighbours,
                "coastline_distance_m": coast_value,
                "waterways": infra["waterways"],
                "gullies": infra["gullies"],
                "pipes": infra["pipes"],
            }
    except CsvFormatError as exc:
        budget.error("malformed_jsonl", str(exc), file=file)
    budget.report.stats["relations.records"] = n
    return relations


# --------------------------------------------------------------------------- #
# Whole-dataset validation
# --------------------------------------------------------------------------- #


def validate_dataset(
    data_dir: str | Path,
    *,
    max_errors: int = 200,
    require_relations: bool = False,
    compute_digests: bool = False,
    keep_rows: bool = False,
) -> ValidationReport:
    """Validate every file of a processed dataset.

    Parameters
    ----------
    data_dir:
        Directory holding ``property_details.csv``, ``property_ground_truth.csv``,
        ``his_flood.csv`` and optionally ``splits.csv`` / ``spatial_relations.jsonl``.
    require_relations:
        Treat a missing ``spatial_relations.jsonl`` as an error.  The dataset
        builder needs it for the full context, the validator by itself does not.
    keep_rows:
        Keep parsed rows in the report (``report.stats["_tables"]``) so callers can
        reuse them instead of reading each CSV twice.
    """
    data_dir = Path(data_dir)
    report = ValidationReport(data_dir=data_dir)
    budget = _Budget(report, max_errors=max_errors)

    if not data_dir.is_dir():
        budget.error("missing_directory", f"{data_dir} is not a directory")
        return report

    spec = DatasetSpec(directory=data_dir)
    tables: Dict[str, Dict[int, Dict[str, Any]]] = {}

    for file_spec in FILES:
        path = spec.path(file_spec)
        if not path.is_file():
            if file_spec.optional:
                report.warnings.append(
                    Issue("missing_optional_file", f"{file_spec.filename} not found", file=file_spec.filename)
                )
                continue
            budget.error("missing_file", "required file not found", file=file_spec.filename)
            continue
        rows, n_rows = _read_table(file_spec, path, budget)
        tables[file_spec.filename] = rows
        report.stats[file_spec.filename] = {"rows": n_rows, "unique_keys": len(rows)}
        if compute_digests:
            report.digests[file_spec.filename] = file_digest(path)

    details = tables.get(PROPERTY_FILE, {})
    labels = tables.get(GROUND_TRUTH_FILE, {})
    history = tables.get(HISTORY_FILE, {})
    splits = tables.get(SPLITS_FILE, {})

    # ---- cross-file key consistency ------------------------------------- #
    if details:
        for name, table in ((GROUND_TRUTH_FILE, labels), (HISTORY_FILE, history), (SPLITS_FILE, splits)):
            if not table:
                continue
            orphan = [k for k in table if k not in details]
            if orphan:
                budget.error(
                    "unknown_key",
                    f"{len(orphan)} key(s) in {name} do not exist in {PROPERTY_FILE}; "
                    f"first: {sorted(orphan)[:5]}",
                    file=name,
                    field="SEGPAR",
                )
        missing_labels = [k for k in details if labels and k not in labels]
        if missing_labels:
            budget.warn(
                "unlabelled_parcel",
                f"{len(missing_labels)} parcel(s) have no ground-truth row; first: {sorted(missing_labels)[:5]}",
                file=PROPERTY_FILE,
            )

    # ---- class distribution --------------------------------------------- #
    if labels:
        distribution = {t: {str(level): 0 for level in range(LEVEL_MIN, LEVEL_MAX + 1)} for t in FLOOD_TYPES}
        for row in labels.values():
            for flood in FLOOD_TYPES:
                value = row.get(LEVEL_COLUMN[flood])
                if value is None:
                    continue
                distribution[flood][str(int(value))] += 1
        report.stats["label_distribution"] = distribution
        if splits:
            per_split = {"train": 0, "test": 0, "val": 0}
            for key, row in splits.items():
                per_split[str(row.get("split"))] = per_split.get(str(row.get("split")), 0) + 1
            report.stats["split_counts"] = per_split

    if history:
        flooded = {"1974": 0, "2011": 0, "2022": 0}
        for row in history.values():
            for year, column in schema.HISTORY_COLUMN.items():
                flooded[year] += int(row.get(column) or 0)
        report.stats["flooded_parcels"] = flooded

    # ---- spatial relations ---------------------------------------------- #
    relations: Dict[int, Dict[str, Any]] = {}
    relations_path = spec.relations_path()
    if relations_path.is_file():
        relations = _read_relations(relations_path, budget)
        report.stats["relations.records"] = len(relations)
        if details:
            orphan = [k for k in relations if k not in details]
            if orphan:
                budget.error("unknown_key",
                             f"{len(orphan)} key(s) in {RELATIONS_FILE} are not parcels; "
                             f"first: {sorted(orphan)[:5]}",
                             file=RELATIONS_FILE)
            missing = [k for k in details if k not in relations]
            if missing and len(missing) == len(details):
                budget.error("missing_relations", "no parcel has a spatial-relations record",
                             file=RELATIONS_FILE)
            elif missing:
                budget.warn("partial_relations",
                            f"{len(missing)}/{len(details)} parcel(s) lack spatial relations; "
                            f"first: {sorted(missing)[:5]}",
                            file=RELATIONS_FILE)
        dangling = 0
        for record in relations.values():
            for neighbour in record["neighbors"]:
                if details and neighbour not in details:
                    dangling += 1
        if dangling:
            budget.warn("dangling_neighbor",
                        f"{dangling} neighbour reference(s) point outside the dataset; they are ignored at build time",
                        file=RELATIONS_FILE)
        no_neighbours = sum(1 for r in relations.values() if not r["neighbors"])
        report.stats["relations.without_neighbors"] = no_neighbours
    elif require_relations:
        budget.error("missing_file", "required for context building but not found",
                     file=RELATIONS_FILE)
    else:
        report.warnings.append(Issue(
            "missing_optional_file",
            "spatial_relations.jsonl not found; prompts will be built without neighbourhood context",
            file=RELATIONS_FILE,
        ))

    if budget.truncated:
        report.warnings.append(Issue(
            "errors_truncated",
            f"stopped after {max_errors} errors; fix these and re-run",
        ))

    if keep_rows:
        report.stats["_tables"] = tables | {RELATIONS_FILE: relations}
    return report


# --------------------------------------------------------------------------- #
# Loaders used by the rest of the package
# --------------------------------------------------------------------------- #


class Dataset:
    """An in-memory, already-validated processed dataset."""

    def __init__(self, report: ValidationReport):
        tables = report.stats.get("_tables")
        if not tables:
            raise RuntimeError("Dataset requires validate_dataset(..., keep_rows=True)")
        self.report = report
        self.details: Dict[int, Dict[str, Any]] = tables.get(PROPERTY_FILE, {})
        self.labels: Dict[int, Dict[str, Any]] = tables.get(GROUND_TRUTH_FILE, {})
        self.history: Dict[int, Dict[str, Any]] = tables.get(HISTORY_FILE, {})
        self.splits: Dict[int, Dict[str, Any]] = tables.get(SPLITS_FILE, {})
        self.relations: Dict[int, Dict[str, Any]] = tables.get(RELATIONS_FILE, {})
        self.directory = report.data_dir

    def __len__(self) -> int:
        return len(self.details)

    @property
    def ids(self) -> List[int]:
        return sorted(self.details)

    def label_vector(self, parcel: int) -> Optional[List[int]]:
        row = self.labels.get(parcel)
        if row is None:
            return None
        values = [row.get(LEVEL_COLUMN[t]) for t in FLOOD_TYPES]
        if any(v is None for v in values):
            return None
        return [int(v) for v in values]

    def history_vector(self, parcel: int) -> List[int]:
        row = self.history.get(parcel, {})
        return [int(row.get(schema.HISTORY_COLUMN[y]) or 0) for y in schema.HISTORY_YEARS]

    def split_of(self, parcel: int) -> Optional[str]:
        row = self.splits.get(parcel)
        return None if row is None else str(row.get("split"))

    def relation(self, parcel: int) -> Optional[Dict[str, Any]]:
        return self.relations.get(parcel)


def load_dataset(
    data_dir: str | Path,
    *,
    max_errors: int = 200,
    require_relations: bool = False,
) -> Dataset:
    """Validate *data_dir* and return it in memory.  Raises on any error."""
    report = validate_dataset(
        data_dir,
        max_errors=max_errors,
        require_relations=require_relations,
        keep_rows=True,
    )
    report.raise_if_errors()
    return Dataset(report)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m floodllm.validate",
        description="Check a processed Flood-LLM dataset against docs/DATA_FORMAT.md.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--data-dir", type=Path, help="directory with the processed CSVs")
    parser.add_argument("--strict", action="store_true",
                        help="also fail on warnings (recommended before publishing)")
    parser.add_argument("--require-relations", action="store_true",
                        help="treat spatial_relations.jsonl as mandatory")
    parser.add_argument("--max-errors", type=int, default=200)
    parser.add_argument("--json", type=Path, metavar="FILE", help="write the full report as JSON")
    parser.add_argument("--digest", action="store_true", help="also report SHA-256 of each file")
    parser.add_argument("--print-spec", action="store_true",
                        help="print the column contract (Markdown) and exit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.print_spec:
        print(schema.render_markdown_spec())
        return 0
    if args.data_dir is None:
        print("error: --data-dir is required (or use --print-spec)", file=sys.stderr)
        return 2

    report = validate_dataset(
        args.data_dir,
        max_errors=args.max_errors,
        require_relations=args.require_relations,
        compute_digests=args.digest,
    )
    print(report.summary())
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.as_dict(), indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
        print(f"report written to {args.json}")

    if not report.ok:
        return 1
    if args.strict and report.warnings:
        print("strict mode: failing because of warnings", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
