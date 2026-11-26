"""Console entry points declared in ``pyproject.toml``."""

from __future__ import annotations

from typing import Optional, Sequence

from . import dataset, evaluate, validate


def validate_main(argv: Optional[Sequence[str]] = None) -> int:
    return validate.main(argv)


def build_main(argv: Optional[Sequence[str]] = None) -> int:
    return dataset.main(argv)


def evaluate_main(argv: Optional[Sequence[str]] = None) -> int:
    return evaluate.main(argv)


__all__ = ["validate_main", "build_main", "evaluate_main"]
