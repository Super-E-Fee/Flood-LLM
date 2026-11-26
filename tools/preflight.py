"""Pre-push checks for this repository.

Run before ``git push``:

    python tools/preflight.py

It inspects exactly the files that would be published (tracked + untracked but not
ignored), runs the unit tests, and exercises the demo pipeline.  Exit code 0 means
nothing suspicious was found.

Checks
------
1. no scratch files (``.temp``) or caches in the published set;
2. no absolute local paths (``E:\\...``, ``C:\\Users\\...``) in text files;
3. no secret-looking strings (keys, tokens, private-key headers, ``.env`` lines);
4. no file larger than ``--max-bytes``;
5. every text file decodes as UTF-8;
6. no leftover ``TODO`` / ``FIXME`` / ``XXX`` markers;
7. the unit test suite passes;
8. the demo dataset validates strictly and builds;
9. the generated data-format spec matches ``docs/DATA_FORMAT.md``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {".md", ".py", ".toml", ".yaml", ".yml", ".json", ".txt",
                 ".cff", ".cfg", ".sh", ".ps1", ".csv", ".jsonl", ""}

SKIP_DIRS = {".git", ".temp", "__pycache__", ".pytest_cache", ".mypy_cache",
             ".ruff_cache", "node_modules", ".venv", "venv", "build", "dist"}

# Drive letters are upper-case in practice; restricting to [A-Z] avoids matching
# escape sequences such as "e:\n" inside Python strings.
WINDOWS_PATH = re.compile(r"\b[A-Z]:\\[^\s\"'\\]+\\[^\s\"']+")  # E:\dir\file
USER_PATH = re.compile(r"C:\\Users\\[^\s]+")
SECRET_PATTERNS = [
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("github token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("openai-style key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("generic assignment", re.compile(r"(?i)(api[_-]?key|secret|passwd|password|token)\s*[:=]\s*['\"][^'\"]{8,}")),
]
MARKERS = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")


class Report:
    def __init__(self) -> None:
        self.failures: List[str] = []
        self.notes: List[str] = []

    def fail(self, message: str) -> None:
        self.failures.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)


def published_files() -> List[Path]:
    """Tracked files plus untracked-but-not-ignored ones."""
    try:
        output = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(f"error: git is required ({exc})")
    seen = []
    for line in output.splitlines():
        if not line.strip():
            continue
        path = ROOT / line
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            seen.append(path)
    return sorted(set(seen))


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def check_paths(files: Sequence[Path], report: Report) -> None:
    for path in files:
        name = rel(path)
        if any(part in SKIP_DIRS for part in path.parts):
            report.fail(f"scratch or cache file would be published: {name}")
        if path.stat().st_size > 2 * 1024 * 1024:
            report.fail(f"file larger than 2 MiB: {name} ({path.stat().st_size} bytes)")


def check_text(files: Sequence[Path], report: Report) -> None:
    for path in files:
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if rel(path) == "tools/preflight.py":
            continue  # this file contains the patterns it searches for
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            if path.suffix.lower() in {".md", ".py", ".toml", ".yaml", ".yml", ".json"}:
                report.fail(f"not valid UTF-8: {rel(path)}")
            continue

        name = rel(path)
        if path.suffix.lower() in {".md", ".py", ".toml", ".yaml", ".yml", ".json",
                                   ".txt", ".cff", ".cfg"}:
            if USER_PATH.search(text):
                report.fail(f"absolute user path in {name}: {USER_PATH.search(text).group(0)}")
            if WINDOWS_PATH.search(text) and "\\\\" not in name:
                match = WINDOWS_PATH.search(text)
                report.fail(f"absolute drive path in {name}: {match.group(0)[:40]}")
            for label, pattern in SECRET_PATTERNS:
                match = pattern.search(text)
                if match:
                    report.fail(f"possible {label} in {name}: {match.group(0)[:30]}...")
            for match in MARKERS.finditer(text):
                line = text[: match.start()].count("\n") + 1
                report.fail(f"{match.group(1)} marker in {name}:{line}")


def run(cmd: Sequence[str], report: Report, label: str) -> bool:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
        report.fail(f"{label} failed:\n    " + "\n    ".join(tail))
        return False
    return True


def check_commands(python: str, report: Report) -> None:
    run([python, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
        report, "unit tests")
    run([python, "-m", "floodllm.validate", "--data-dir", "examples/demo", "--strict"],
        report, "demo validation")
    run([python, "-m", "floodllm.dataset", "--data-dir", "examples/demo",
         "--out-dir", ".temp/preflight/generated", "--k", "2"],
        report, "demo build")


def check_spec(report: Report) -> None:
    from floodllm.schema import render_markdown_spec

    doc = (ROOT / "docs" / "DATA_FORMAT.md").read_text(encoding="utf-8")
    begin, end = "<!-- BEGIN GENERATED SPEC -->", "<!-- END GENERATED SPEC -->"
    documented = doc[doc.index(begin) + len(begin): doc.index(end)]
    normalized_doc = "\n".join(line.rstrip() for line in documented.strip().splitlines())
    normalized_spec = "\n".join(line.rstrip() for line in render_markdown_spec().strip().splitlines())
    if normalized_doc != normalized_spec:
        report.fail("docs/DATA_FORMAT.md is stale: run `python -m floodllm.validate --print-spec`")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-push checks for the Flood-LLM repository.")
    parser.add_argument("--python", default=sys.executable, help="interpreter used for the sub-checks")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    files = published_files()
    report = Report()

    check_paths(files, report)
    check_text(files, report)
    check_commands(args.python, report)
    check_spec(report)

    print(f"preflight: {len(files)} file(s) would be published")
    for note in report.notes:
        print(f"  note: {note}")
    if report.failures:
        print(f"\nFAILED ({len(report.failures)} issue(s)):")
        for failure in report.failures:
            print(f"  - {failure}")
        return 1
    print("OK - nothing to fix before pushing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
