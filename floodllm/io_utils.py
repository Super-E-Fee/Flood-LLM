"""Small I/O helpers shared by validation, dataset building and evaluation.

Only the standard library is used here, so a 519,009-row CSV can be streamed on a
laptop with no pandas/geopandas installed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# Geometry columns in the source exports can be several MB long.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "cp1252")


class CsvFormatError(ValueError):
    """The CSV cannot be parsed at all (bad quoting, mixed widths, ...)."""


def open_text(path: Path) -> io.TextIOWrapper:
    """Open *path* for reading, trying the encodings seen in the BCC exports."""
    last: Optional[UnicodeDecodeError] = None
    for encoding in _ENCODINGS:
        try:
            handle = open(path, "r", encoding=encoding, newline="")
            handle.read(4096)  # force the decoder to run
            handle.seek(0)
            return handle
        except UnicodeDecodeError as exc:  # pragma: no cover - depends on file
            last = exc
            try:
                handle.close()
            except Exception:
                pass
    raise CsvFormatError(f"cannot decode {path}: {last}")


def read_header(path: Path) -> List[str]:
    """Return the header of a CSV file, stripped of a possible UTF-8 BOM."""
    with open_text(path) as handle:
        try:
            header = next(csv.reader(handle))
        except StopIteration:  # empty file
            return []
    return [h.strip().lstrip("\ufeff") for h in header]


def iter_dict_rows(
    path: Path,
    expected_header: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> Iterator[Tuple[int, Dict[str, str]]]:
    """Yield ``(line_number, row)`` for a CSV file.

    ``line_number`` is 1-based and counts the header, so it matches what a text
    editor shows.  Rows with a different width than the header raise
    :class:`CsvFormatError` instead of silently shifting columns.
    """
    with open_text(path) as handle:
        reader = csv.reader(handle)
        try:
            header = [h.strip().lstrip("\ufeff") for h in next(reader)]
        except StopIteration:
            return
        if expected_header is not None and header != list(expected_header):
            raise CsvFormatError(
                f"{path.name}: header changed mid-file: {header!r} != {list(expected_header)!r}"
            )
        width = len(header)
        for line_no, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != width:
                raise CsvFormatError(
                    f"{path.name}:{line_no}: expected {width} fields, found {len(row)}"
                )
            yield line_no, dict(zip(header, row))
            if limit is not None and line_no - 1 >= limit:
                return


def read_jsonl(path: Path, limit: Optional[int] = None) -> Iterator[Tuple[int, Any]]:
    """Yield ``(line_number, object)`` for a JSONL file, skipping blank lines."""
    with open_text(path) as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise CsvFormatError(f"{path.name}:{line_no}: invalid JSON ({exc})") from exc
            if limit is not None and line_no >= limit:
                return


def write_json(path: Path, obj: Any, indent: Optional[int] = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=indent, ensure_ascii=False)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file: lets a user pin the exact dataset they trained on."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def human_bytes(num: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(num) < 1024.0 or unit == "TiB":
            return f"{num:3.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} TiB"  # pragma: no cover
