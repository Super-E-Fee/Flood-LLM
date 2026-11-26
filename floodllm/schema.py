"""Machine-readable description of the processed Flood-LLM dataset.

This module is the *single source of truth* for the data format.  The validator,
the dataset builder and ``docs/DATA_FORMAT.md`` all derive from the declarations
below, so the documentation cannot silently drift away from the code:

    python -m floodllm.validate --print-spec   # regenerate the column tables

If you change a column here, ``validate`` will start rejecting data that does not
match, and ``--print-spec`` will show the new contract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

# --------------------------------------------------------------------------- #
# Task definition (paper, Section 2.2.4 / Eq. 6)
# --------------------------------------------------------------------------- #

#: Order matters: every vector in the paper, every prompt and every prediction is
#: ``[creek, river, storm tide, overland flow]``.
FLOOD_TYPES: Tuple[str, ...] = ("creek", "river", "storm", "overland")

FLOOD_DISPLAY: Dict[str, str] = {
    "creek": "Creek flood",
    "river": "River flood",
    "storm": "Storm tide flood",
    "overland": "Overland flow flood",
}

LEVEL_MIN = 0
LEVEL_MAX = 3

#: 0 = no exposure, 1 = low, 2 = medium, 3 = high (BCC coding, see paper p. 9).
LEVEL_MEANING: Dict[int, str] = {
    0: "no exposure",
    1: "low",
    2: "medium",
    3: "high",
}

#: Historical flood extents joined onto parcels (paper, Eq. 5).
HISTORY_YEARS: Tuple[str, ...] = ("1974", "2011", "2022")

#: Per-flood label column in ``property_ground_truth.csv``.
LEVEL_COLUMN: Dict[str, str] = {
    "creek": "c_level",
    "river": "r_level",
    "storm": "s_level",
    "overland": "o_level",
}

#: Per-year flag column in ``his_flood.csv``.
HISTORY_COLUMN: Dict[str, str] = {year: f"{year}_flooded" for year in HISTORY_YEARS}

# --------------------------------------------------------------------------- #
# Spatial sanity bounds for the Brisbane study area (MGA56 / GDA94 -> WGS84)
# --------------------------------------------------------------------------- #

#: (lon_min, lat_min, lon_max, lat_max); the observed 519,009 parcels sit inside it.
BRISBANE_BBOX: Tuple[float, float, float, float] = (152.5, -27.75, 153.6, -27.0)

#: Plausible ground elevation in metres AHD (observed: -5.95 .. 648.41).
ELEVATION_RANGE: Tuple[float, float] = (-20.0, 700.0)

#: Upper bound for a parcel-to-coastline distance in metres (~20 km in practice).
MAX_COASTLINE_DISTANCE_M = 100_000.0

#: Default retrieval threshold eta of Eq. (15) in metres (paper, Section 3.1).
DEFAULT_BUFFER_M = 100.0

# --------------------------------------------------------------------------- #
# Filenames of a processed dataset directory
# --------------------------------------------------------------------------- #

PROPERTY_FILE = "property_details.csv"
GROUND_TRUTH_FILE = "property_ground_truth.csv"
HISTORY_FILE = "his_flood.csv"
SPLITS_FILE = "splits.csv"
RELATIONS_FILE = "spatial_relations.jsonl"

SPLIT_VALUES: Tuple[str, ...] = ("train", "test", "val")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Issue:
    """A single problem found while loading/validating a dataset."""

    code: str
    message: str
    file: str = ""
    line: int = 0
    field: str = ""

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        where = self.file or "<dataset>"
        if self.line:
            where += f":{self.line}"
        if self.field:
            where += f" [{self.field}]"
        return f"{where}: {self.message} ({self.code})"


class DataFormatError(ValueError):
    """Raised when a dataset does not satisfy the documented format.

    ``issues`` always holds at least one :class:`Issue`; the string form lists the
    first few so a CLI user immediately sees what is wrong.
    """

    def __init__(self, issues: Iterable[Issue], headline: str = "invalid dataset"):
        self.issues: List[Issue] = list(issues)
        self.headline = headline
        shown = "\n".join(f"  - {i}" for i in self.issues[:10])
        more = ""
        if len(self.issues) > 10:
            more = f"\n  ... and {len(self.issues) - 10} more"
        super().__init__(f"{headline} ({len(self.issues)} problem(s)):\n{shown}{more}")


# --------------------------------------------------------------------------- #
# Column / file declarations
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Column:
    """One column of a CSV file in the processed dataset."""

    name: str
    kind: str  # id | int | float | level | flag | str
    required: bool = True
    unique: bool = False
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[Tuple[str, ...]] = None
    unit: str = ""
    doc: str = ""

    @property
    def nullable(self) -> bool:
        return not self.required

    def check(self, raw: Any) -> Tuple[Optional[Any], Optional[str]]:
        """Parse and range-check one value.  Returns ``(value, error_message)``."""
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if self.required:
                return None, "required value is empty"
            return None, None

        text = raw.strip() if isinstance(raw, str) else raw
        if self.kind == "str":
            value = str(text).strip().lower()
            if self.choices is not None and value not in self.choices:
                return None, f"expected one of {list(self.choices)}, got {raw!r}"
            return value, None
        try:
            if self.kind == "float":
                value: Any = float(text)
                if not math.isfinite(value):
                    return None, f"expected a finite number, got {raw!r}"
            else:
                value = _parse_int(text)
        except (TypeError, ValueError):
            return None, f"expected {self.kind}, got {raw!r}"

        if self.kind == "level" and not (LEVEL_MIN <= value <= LEVEL_MAX):
            return None, f"flood level must be in {{{LEVEL_MIN}..{LEVEL_MAX}}}, got {value}"
        if self.kind == "flag" and value not in (0, 1):
            return None, f"binary flag must be 0 or 1, got {value}"
        if self.kind == "id" and value <= 0:
            return None, f"identifier must be positive, got {value}"
        if self.minimum is not None and value < self.minimum:
            return None, f"value {value} is below the allowed minimum {self.minimum}"
        if self.maximum is not None and value > self.maximum:
            return None, f"value {value} is above the allowed maximum {self.maximum}"
        return value, None


def _parse_int(raw: Any) -> int:
    """Parse an integer that may be written in float form (``25269200.0000``)."""
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw) or abs(raw - round(raw)) > 1e-9:
            raise ValueError(f"not an integer: {raw!r}")
        return int(round(raw))
    text = str(raw).strip().strip('"')
    if not text:
        raise ValueError("empty")
    try:
        return int(text)
    except ValueError:
        pass
    value = float(text)
    if not math.isfinite(value) or abs(value - round(value)) > 1e-9:
        raise ValueError(f"not an integer: {raw!r}")
    return int(round(value))


@dataclass(frozen=True)
class FileSpec:
    """A CSV file of the processed dataset."""

    filename: str
    columns: Tuple[Column, ...]
    key: str = "SEGPAR"
    optional: bool = False
    doc: str = ""

    @property
    def required_columns(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.required)

    def column(self, name: str) -> Optional[Column]:
        for col in self.columns:
            if col.name == name:
                return col
        return None


PROPERTY_DETAILS = FileSpec(
    filename=PROPERTY_FILE,
    doc="One row per cadastral parcel: centroid, ground elevation, geometry scalars.",
    columns=(
        Column("SEGPAR", "id", unique=True,
               doc="Brisbane City Council parcel identifier; primary key of the dataset."),
        Column("ID_ML", "int", required=False, unique=True, minimum=0,
               doc="Legacy sequential index (0..n-1) used by the original pickles; kept for traceability."),
        Column("height", "float", minimum=ELEVATION_RANGE[0], maximum=ELEVATION_RANGE[1],
               unit="m AHD",
               doc="Ground elevation at the parcel centroid, rasterised from the Brisbane contour map "
                   "(ArcGIS 'Raster to Point' -> RASTERVALU)."),
        Column("longitude", "float", minimum=BRISBANE_BBOX[0], maximum=BRISBANE_BBOX[2],
               unit="degrees_east", doc="WGS84 longitude of the parcel centroid."),
        Column("latitude", "float", minimum=BRISBANE_BBOX[1], maximum=BRISBANE_BBOX[3],
               unit="degrees_north", doc="WGS84 latitude of the parcel centroid."),
        Column("SHAPE_Leng", "float", required=False, minimum=0.0, unit="m",
               doc="Parcel perimeter (ArcGIS field)."),
        Column("SHAPE_Area", "float", required=False, minimum=0.0, unit="m^2",
               doc="Parcel area (ArcGIS field); used for the Affected Property Area metric."),
    ),
)

PROPERTY_GROUND_TRUTH = FileSpec(
    filename=GROUND_TRUTH_FILE,
    doc="One row per parcel: the four council flood-risk levels (Eq. 6).",
    columns=(
        Column("SEGPAR", "id", unique=True, doc="Parcel identifier, joins property_details.csv."),
        Column("ID_ML", "int", required=False, minimum=0,
               doc="Legacy sequential index, mirrors property_details.csv."),
        Column("c_level", "level", doc="Creek flood risk level, 0-3."),
        Column("r_level", "level", doc="River flood risk level, 0-3."),
        Column("s_level", "level", doc="Storm tide flood risk level, 0-3."),
        Column("o_level", "level", doc="Overland flow risk level, 0-3."),
    ),
)

HISTORY = FileSpec(
    filename=HISTORY_FILE,
    doc="One row per parcel: whether the observed 1974/2011/2022 flood extents covered it (Eq. 5).",
    columns=(
        Column("SEGPAR", "id", unique=True, doc="Parcel identifier."),
        Column("ID_ML", "int", required=False, minimum=0, doc="Legacy sequential index."),
        Column("1974_flooded", "flag", doc="1 if the 1974 mapped extent covers the parcel."),
        Column("2011_flooded", "flag", doc="1 if the 2011 mapped extent covers the parcel."),
        Column("2022_flooded", "flag", doc="1 if the 2022 mapped extent covers the parcel."),
    ),
)

SPLITS = FileSpec(
    filename=SPLITS_FILE,
    optional=True,
    doc="Explicit train/test assignment. The paper uses a suburb-level spatial hold-out "
        "(38 training suburbs, 152 test suburbs); supply the resulting per-parcel split here.",
    columns=(
        Column("SEGPAR", "id", unique=True, doc="Parcel identifier."),
        Column("split", "str", choices=SPLIT_VALUES,
               doc="One of train / test / val."),
    ),
)

#: Every CSV file of a processed dataset, in dependency order.
FILES: Tuple[FileSpec, ...] = (PROPERTY_DETAILS, PROPERTY_GROUND_TRUTH, HISTORY, SPLITS)


@dataclass(frozen=True)
class DatasetSpec:
    """A complete processed dataset directory."""

    directory: Path
    files: Tuple[FileSpec, ...] = FILES
    relations: str = RELATIONS_FILE

    def path(self, spec: FileSpec) -> Path:
        return self.directory / spec.filename

    def relations_path(self) -> Path:
        return self.directory / self.relations

    def missing_required(self) -> List[str]:
        out = []
        for spec in self.files:
            if not spec.optional and not self.path(spec).is_file():
                out.append(spec.filename)
        return out


# --------------------------------------------------------------------------- #
# JSONL record layouts (spatial relations + model predictions)
# --------------------------------------------------------------------------- #

RELATION_KEYS: Tuple[str, ...] = ("SEGPAR", "neighbors", "coastline_distance_m",
                                  "waterways", "gullies", "pipes")

PREDICTION_KEYS: Tuple[str, ...] = ("prompt", "predict", "label")


def level_vector(row: Mapping[str, Any]) -> List[int]:
    """``[creek, river, storm, overland]`` for one ground-truth row."""
    return [int(row[LEVEL_COLUMN[t]]) for t in FLOOD_TYPES]


# --------------------------------------------------------------------------- #
# Markdown rendering (keeps docs/DATA_FORMAT.md honest)
# --------------------------------------------------------------------------- #


def render_markdown_spec() -> str:
    """Render the column contract as Markdown tables."""
    lines: List[str] = []
    lines.append("<!-- generated by `python -m floodllm.validate --print-spec` -->")
    for spec in FILES:
        tag = "optional" if spec.optional else "required"
        lines.append("")
        lines.append(f"### `{spec.filename}` ({tag})")
        lines.append("")
        if spec.doc:
            lines.append(spec.doc)
            lines.append("")
        lines.append("| column | type | required | constraint | unit | meaning |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for col in spec.columns:
            bounds = []
            if col.unique:
                bounds.append("unique")
            if col.kind == "level":
                bounds.append(f"{LEVEL_MIN}..{LEVEL_MAX}")
            if col.kind == "flag":
                bounds.append("0/1")
            if col.choices:
                bounds.append("one of " + " / ".join(col.choices))
            if col.minimum is not None:
                bounds.append(f">= {_fmt(col.minimum)}")
            if col.maximum is not None:
                bounds.append(f"<= {_fmt(col.maximum)}")
            if not col.required:
                bounds.append("nullable")
            lines.append(
                "| `{name}` | {kind} | {req} | {cons} | {unit} | {doc} |".format(
                    name=col.name,
                    kind=col.kind,
                    req="yes" if col.required else "no",
                    cons=", ".join(bounds) or "-",
                    unit=col.unit or "-",
                    doc=col.doc or "-",
                )
            )
    return "\n".join(lines) + "\n"


def _fmt(value: float) -> str:
    return f"{value:g}"


__all__ = [
    "FLOOD_TYPES", "FLOOD_DISPLAY", "LEVEL_MIN", "LEVEL_MAX", "LEVEL_MEANING",
    "HISTORY_YEARS", "HISTORY_COLUMN", "LEVEL_COLUMN", "BRISBANE_BBOX",
    "ELEVATION_RANGE", "MAX_COASTLINE_DISTANCE_M", "DEFAULT_BUFFER_M",
    "PROPERTY_FILE", "GROUND_TRUTH_FILE", "HISTORY_FILE", "SPLITS_FILE",
    "RELATIONS_FILE", "SPLIT_VALUES", "RELATION_KEYS", "PREDICTION_KEYS",
    "Issue", "DataFormatError", "Column", "FileSpec", "DatasetSpec",
    "PROPERTY_DETAILS", "PROPERTY_GROUND_TRUTH", "HISTORY", "SPLITS", "FILES",
    "level_vector", "render_markdown_spec",
]
