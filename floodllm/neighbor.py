"""The Div-max Neighbor Info Agent (paper, Section 2.4.2, Eq. 21-24).

Given the adjacent parcels of a target property, keep at most ``k`` of them whose
contexts are maximally *different* from each other, and replace every remaining
neighbour by the sentence "``e_j`` is similar to ``f_sim(e_j)``".  This is what
keeps the prompt short while still exposing the target to a diverse neighbourhood.

Two differences from the paper, both deliberate and documented:

* the paper embeds neighbour contexts with a fixed LLM embedding model
  (``d_emb = 1024``, Qwen3/LLaMA3.2 embedding spaces).  Here the default embedder
  is a small, deterministic feature vector (elevation, coastline distance,
  historical flags, counts of gullies/pipes/waterways) so the pipeline runs with
  no GPU and no model download.  Pass ``embedder=`` to use real embeddings.
* Eq. (21) is a subset-selection problem; this module solves it exactly by
  enumeration when the neighbourhood is small (the paper reports
  ``|N_i| ~ 8``, where enumeration is trivial) and falls back to a
  farthest-point greedy selection otherwise.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


#: Paper, Section 3.5: k = 8 was chosen by parameter analysis.
DEFAULT_K = 8

Embedder = Callable[[int], np.ndarray]


@dataclass
class NeighborSelection:
    """Result of the Div-max step for one target property."""

    target: int
    selected: List[int]
    assignments: Dict[int, int]  # summarised neighbour -> representative
    objective: float = 0.0
    method: str = "exact"
    candidates: List[int] = field(default_factory=list)

    @property
    def summarised(self) -> List[int]:
        return sorted(self.assignments)


def feature_embedding(
    details: Mapping[str, Any],
    history: Sequence[int],
    relation: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """A small, deterministic stand-in for the paper's 1024-d LLM embedding.

    Every component is scaled to roughly [0, 1] so that no component dominates the
    Euclidean distances used by Eq. (21) and (22).
    """
    elevation = float(details.get("height") or 0.0) / 100.0
    coast = relation.get("coastline_distance_m") if relation else None
    coast_scaled = (float(coast) / 20000.0) if coast is not None else 0.5
    flags = [float(int(flag)) for flag in history]
    gullies = math.log1p(len((relation or {}).get("gullies") or [])) / 5.0
    pipes = math.log1p(len((relation or {}).get("pipes") or [])) / 5.0
    waterways = math.log1p(len((relation or {}).get("waterways") or [])) / 5.0
    return np.asarray([elevation, coast_scaled, *flags, gullies, pipes, waterways], dtype=float)


def _variance(vectors: np.ndarray) -> float:
    """Eq. (21): squared deviation from the subset mean (population variance)."""
    if len(vectors) == 0:
        return 0.0
    centred = vectors - vectors.mean(axis=0, keepdims=True)
    return float((centred ** 2).sum(axis=1).mean())


def divmax_select(
    candidates: Sequence[int],
    vectors: Mapping[int, np.ndarray],
    k: int = DEFAULT_K,
    *,
    exact_limit: int = 200_000,
    tie_break: Optional[Sequence[int]] = None,
) -> NeighborSelection:
    """Pick at most ``k`` neighbours maximising the variance of Eq. (21).

    ``vectors`` maps every candidate id to its embedding.  Ties are broken
    deterministically (by the order of ``tie_break``, then by id) so repeated runs
    produce byte-identical prompts.

    Subsets are enumerated, matching the paper's "traverse all valid subsets",
    up to 200,000 combinations (e.g. ``|N| = 15, k = 8`` is 6,435 and is
    enumerated).  Only pathological neighbourhoods fall back to the farthest-point
    greedy pass, and ``selection.method`` records which ran.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    ids = list(candidates)
    if k == 0 or not ids:
        return NeighborSelection(target=0, selected=[], assignments={}, objective=0.0)

    order = list(tie_break) if tie_break else []
    rank = {pid: i for i, pid in enumerate(order)}
    ids.sort(key=lambda pid: (rank.get(pid, len(order)), pid))

    if len(ids) <= k:
        chosen = ids
        method = "identity"
        objective = _variance(np.stack([vectors[p] for p in chosen]))
    else:
        from math import comb

        if comb(len(ids), k) <= exact_limit:
            chosen, objective = _exact(ids, vectors, k)
            method = "exact"
        else:
            chosen, objective = _greedy(ids, vectors, k)
            method = "greedy"

    selected_set = set(chosen)
    assignments: Dict[int, int] = {}
    for pid in ids:
        if pid in selected_set:
            continue
        assignments[pid] = _nearest(pid, chosen, vectors)

    return NeighborSelection(
        target=0,
        selected=list(chosen),
        assignments=assignments,
        objective=float(objective),
        method=method,
        candidates=ids,
    )


def _exact(ids: List[int], vectors: Mapping[int, np.ndarray], k: int) -> Tuple[List[int], float]:
    """Enumerate every size-``k`` subset.

    The objective is Eq. (21).  A single-element subset has zero variance by
    definition, so ties (which are total for ``k == 1``) are broken by the total
    distance of the subset from the neighbourhood mean -- i.e. prefer the most
    atypical neighbours, which is what the paper's embedding-distance argument
    implies.  Remaining ties fall back to id order.
    """
    matrix = np.stack([vectors[p] for p in ids])
    mean = matrix.mean(axis=0)
    best: Optional[Tuple[float, float, Tuple[int, ...]]] = None
    for combo in itertools.combinations(ids, k):
        subset = np.stack([vectors[p] for p in combo])
        variance = _variance(subset)
        spread = float((((subset - mean) ** 2).sum(axis=1)).sum())
        key = (round(variance, 12), round(spread, 12))
        if best is None or key > (best[0], best[1]):
            best = (key[0], key[1], combo)
    assert best is not None
    return list(best[2]), best[0]


def _greedy(ids: List[int], vectors: Mapping[int, np.ndarray], k: int) -> Tuple[List[int], float]:
    """Farthest-point traversal: start at the point farthest from the mean."""
    matrix = np.stack([vectors[p] for p in ids])
    mean = matrix.mean(axis=0)
    start = int(np.argmax(((matrix - mean) ** 2).sum(axis=1)))
    chosen = [ids[start]]
    while len(chosen) < k:
        chosen_matrix = np.stack([vectors[p] for p in chosen])
        distances = np.min(
            ((matrix[:, None, :] - chosen_matrix[None, :, :]) ** 2).sum(axis=2), axis=1
        )
        for idx in np.argsort(-distances):
            if ids[int(idx)] not in chosen:
                chosen.append(ids[int(idx)])
                break
        else:  # pragma: no cover - cannot happen while len(chosen) < len(ids)
            break
    return chosen, _variance(np.stack([vectors[p] for p in chosen]))


def _nearest(pid: int, chosen: Sequence[int], vectors: Mapping[int, np.ndarray]) -> int:
    """Eq. (22): the selected neighbour closest in embedding space."""
    target = vectors[pid]
    best_id = chosen[0]
    best = float("inf")
    for candidate in chosen:
        distance = float(((vectors[candidate] - target) ** 2).sum())
        if distance < best - 1e-12 or (abs(distance - best) <= 1e-12 and candidate < best_id):
            best = distance
            best_id = candidate
    return best_id


def build_neighborhood(
    dataset,
    target: int,
    *,
    k: int = DEFAULT_K,
    embedder: Optional[Embedder] = None,
    renderer=None,
    max_neighbours: int = 200,
    order: str = "table",
) -> Tuple[List[Dict[str, Any]], NeighborSelection, int]:
    """Prepare the neighbour texts for one property.

    Returns ``(entries, selection, total_adjacent)`` where ``entries`` is ready for
    :func:`floodllm.context.render_neighborhood_context`.

    ``order`` controls the order of the neighbour blocks in the prompt:

    * ``"table"`` (default): ascending parcel id;
    * ``"selected-first"``: the Div-max selection first, then the summarised ones.
    """
    from .context import ContextRenderer  # local import to avoid a cycle

    renderer = renderer or ContextRenderer(dataset)
    relation = dataset.relation(target) or {}
    candidates = [int(pid) for pid in relation.get("neighbors", []) if int(pid) in dataset.details]
    total_adjacent = len(candidates)
    if max_neighbours and len(candidates) > max_neighbours:
        candidates = candidates[:max_neighbours]

    if embedder is None:
        def embedder(pid: int) -> np.ndarray:  # type: ignore[misc]
            return feature_embedding(
                dataset.details[pid],
                dataset.history_vector(pid),
                dataset.relation(pid),
            )

    vectors = {pid: np.asarray(embedder(pid), dtype=float) for pid in candidates}
    selection = divmax_select(candidates, vectors, k=k, tie_break=candidates)
    selection.target = target

    entries: List[Dict[str, Any]] = []
    for pid in selection.selected:
        entries.append({"parcel": pid, "text": renderer.neighbour_context(pid), "summarised": False})
    for pid in selection.summarised:
        representative = selection.assignments[pid]
        entries.append({
            "parcel": pid,
            "text": f"neighbor property ({pid}) is similar to neighbor property ({representative}).",
            "summarised": True,
        })
    if order == "table":
        entries.sort(key=lambda item: item["parcel"])
    elif order != "selected-first":
        raise ValueError(f"unknown neighbour order {order!r}")
    return entries, selection, total_adjacent


__all__ = [
    "DEFAULT_K", "NeighborSelection", "feature_embedding", "divmax_select",
    "build_neighborhood",
]
