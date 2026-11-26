"""Flood-LLM: property-level flood risk estimation with a multi-agent LLM framework.

The package is deliberately split into two layers:

* **dependency-free core** (``schema``, ``io_utils``, ``validate``, ``prompt``,
  ``context``, ``neighbor``, ``metrics``) that only needs the standard library
  and numpy.  Everything here is covered by ``tests/`` and runs on a CPU-only
  machine.
* **optional heavy layers** (``dataset`` needs nothing extra, but ``baselines``
  needs scikit-learn and ``evaluate`` only needs the core).  Training itself is
  delegated to `LLaMA-Factory <https://github.com/hiyouga/LLaMA-Factory>`_.

Importing the package never imports torch/transformers/geopandas.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .schema import (  # noqa: F401
    FLOOD_TYPES,
    HISTORY_YEARS,
    LEVEL_MAX,
    LEVEL_MIN,
    DataFormatError,
)

__all__ = [
    "__version__",
    "FLOOD_TYPES",
    "HISTORY_YEARS",
    "LEVEL_MIN",
    "LEVEL_MAX",
    "DataFormatError",
]
