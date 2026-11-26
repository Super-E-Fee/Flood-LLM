"""Render the textual context of a property and of its neighbourhood.

This is the "Relevant Info Agent" of the paper (Section 2.4.1, Eq. 17): it turns
the structured rows of the processed dataset into the natural-language ``Rela(e)``
block that the LLM reads.  Rendering is pure string formatting -- no model is
called -- so the same dataset always produces the same prompt.

The wording is documented in ``docs/PROMPTS.md``; the optional LLM rewrite of
this block (``floodllm.agents.LLMSummarizer``) is what the paper's footnote calls
a fixed summary model.
"""

from __future__ import annotations

from typing import Any, Callable, List, Mapping, Optional, Sequence

from .schema import DEFAULT_BUFFER_M, HISTORY_YEARS

#: How many items of one infrastructure layer are printed in full (Table 7 of
#: the paper shows a truncated list).  The rest is reported as a count.
DEFAULT_MAX_INFRA = 10
from .validate import Dataset


def _fmt(value: Any, digits: int) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "unknown"


def _yes_no(flag: int) -> str:
    return "reached" if flag else "did not reach"


def _render_pipes(items: Sequence[Mapping[str, Any]], limit: int = DEFAULT_MAX_INFRA) -> str:
    if not items:
        return "no pipes"
    shown = list(items[:limit])
    extra = len(items) - len(shown)
    parts: List[str] = []
    for item in shown:
        pieces = []
        if item.get("asset_id") not in (None, ""):
            pieces.append(f"name: {item['asset_id']}")
        if item.get("pipe_type") not in (None, ""):
            pieces.append(f"type: {item['pipe_type']}")
        if item.get("width") not in (None, ""):
            pieces.append(f"width: {item['width']}")
        if item.get("start") and item.get("end"):
            start, end = item["start"], item["end"]
            pieces.append(
                "start from "
                f"({_fmt(start[0], 4)}, {_fmt(start[1], 4)}) end at "
                f"({_fmt(end[0], 4)}, {_fmt(end[1], 4)})"
            )
        pieces.append(f"distance {_fmt(item.get('distance_m'), 1)} m")
        parts.append(", ".join(pieces))
    return "[" + "; ".join(parts) + "]" + (f" and {extra} more within the buffer" if extra else "")


def _render_waterways(items: Sequence[Mapping[str, Any]], limit: int = DEFAULT_MAX_INFRA) -> str:
    if not items:
        return "no waterways"
    shown = list(items[:limit])
    extra = len(items) - len(shown)
    parts: List[str] = []
    for item in shown:
        pieces = []
        if item.get("name") not in (None, "", "None"):
            pieces.append(f"name: {item['name']}")
        if item.get("start") and item.get("end"):
            start, end = item["start"], item["end"]
            pieces.append(
                "start from "
                f"({_fmt(start[0], 4)}, {_fmt(start[1], 4)}) end at "
                f"({_fmt(end[0], 4)}, {_fmt(end[1], 4)})"
            )
        pieces.append(f"distance {_fmt(item.get('distance_m'), 1)} m")
        parts.append(", ".join(pieces))
    return "[" + "; ".join(parts) + "]" + (f" and {extra} more within the buffer" if extra else "")


def _render_gullies(items: Sequence[Mapping[str, Any]], limit: int = DEFAULT_MAX_INFRA) -> str:
    if not items:
        return "none"
    shown = list(items[:limit])
    extra = len(items) - len(shown)
    parts: List[str] = []
    for item in shown:
        label = item.get("asset_id")
        distance = _fmt(item.get("distance_m"), 1)
        parts.append(f"{label} ({distance} m)" if label else f"({distance} m)")
    return "[" + "; ".join(parts) + "]" + (f" and {extra} more within the buffer" if extra else "")


def render_property_context(
    parcel: int,
    details: Mapping[str, Any],
    history: Sequence[int],
    relation: Optional[Mapping[str, Any]] = None,
    *,
    name: str = "the target property",
    buffer_m: float = DEFAULT_BUFFER_M,
    max_infra: int = DEFAULT_MAX_INFRA,
) -> str:
    """One property's ``Rela(e)`` block.

    ``details`` is a parsed row of ``property_details.csv``, ``history`` the three
    0/1 flags in the order 1974, 2011, 2022, ``relation`` the matching record of
    ``spatial_relations.jsonl`` (or ``None`` when unavailable).
    """
    if len(history) != len(HISTORY_YEARS):
        raise ValueError(f"history must have {len(HISTORY_YEARS)} values, got {len(history)}")

    lat = _fmt(details.get("latitude"), 6)
    lon = _fmt(details.get("longitude"), 6)
    elevation = _fmt(details.get("height"), 3)

    history_lines = "".join(
        f"- {year} flood {_yes_no(int(flag))} {name}.\n"
        for year, flag in zip(HISTORY_YEARS, history)
    )

    if relation is None:
        drainage = (
            f"- Gullies nearby {name}: not available.\n"
            f"- Storm-water from these gullies is conveyed into the following pipes: not available.\n"
            f"- Open waterways (potential upstream inflow) within {buffer_m:g} m of {name}: not available.\n"
            f"- Shortest horizontal distance of {name} to the nearest coastline: not available."
        )
    else:
        gullies = relation.get("gullies") or []
        pipes = relation.get("pipes") or []
        waterways = relation.get("waterways") or []
        coast = relation.get("coastline_distance_m")
        gully_text = f"{len(gullies)}" + (
            f" {_render_gullies(gullies, max_infra)}" if gullies else " (none within the buffer)")
        drainage = (
            f"- Gullies nearby {name}: {gully_text}.\n"
            f"- Storm-water from these gullies is conveyed into the following pipes: "
            f"{_render_pipes(pipes, max_infra)}.\n"
            f"- Open waterways (potential upstream inflow) within {buffer_m:g} m of "
            f"{name}: {_render_waterways(waterways, max_infra)}.\n"
            f"- Shortest horizontal distance of {name} to the nearest coastline: "
            f"{_fmt(coast, 1) + ' m' if coast is not None else 'unknown'}."
        )

    return (
        f"{name} profile\n"
        f"{name} Coordinates: lat = {lat}°, lon = {lon}°, ground elevation = {elevation} m (AHD).\n"
        "\n"
        f"{name} Flood-experience summary\n"
        f"{history_lines}"
        "\n"
        f"{name} Drainage setting\n"
        f"{drainage}"
    )


def render_neighborhood_context(
    target: int,
    neighbours: Sequence[Mapping[str, Any]],
    *,
    total_adjacent: Optional[int] = None,
    buffer_m: float = DEFAULT_BUFFER_M,
) -> str:
    """The ``D_max(e)`` block: every selected neighbour plus the summarised ones.

    ``neighbours`` items must have ``{"parcel": int, "text": str, "summarised": bool}``
    where a summarised entry's ``text`` is the "X is similar to Y" sentence.
    """
    total = len(neighbours) if total_adjacent is None else total_adjacent
    lines = [
        "The target property has the following neighboring properties:",
        f"Total {len(neighbours)} described neighbors (out of {total} adjacent parcels).",
        "Their information is as follows:",
    ]
    for item in neighbours:
        lines.append(f"neighbor property ({item['parcel']}):")
        lines.append(item["text"].strip())
    return "\n".join(lines)


class ContextRenderer:
    """Convenience wrapper that pulls the rows out of a :class:`Dataset`.

    ``transform`` optionally post-processes every rendered block.  The paper's
    Relevant Info Agent rewrites ``Rela(e)`` with a fixed LLM before it enters the
    prompt, so pass ``transform=LLMSummarizer(...)`` for that behaviour (and no
    transform at all to keep the raw text).
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        buffer_m: float = DEFAULT_BUFFER_M,
        transform: Optional[Callable[[str], str]] = None,
        max_infra: int = DEFAULT_MAX_INFRA,
    ):
        self.dataset = dataset
        self.buffer_m = float(buffer_m)
        self.transform = transform
        self.max_infra = int(max_infra)

    def _apply(self, text: str) -> str:
        return self.transform(text) if self.transform is not None else text

    def property_context(self, parcel: int, *, name: Optional[str] = None) -> str:
        details = self.dataset.details[parcel]
        history = self.dataset.history_vector(parcel)
        relation = self.dataset.relation(parcel)
        return self._apply(render_property_context(
            parcel,
            details,
            history,
            relation,
            name=name or "the target property",
            buffer_m=self.buffer_m,
            max_infra=self.max_infra,
        ))

    def neighbour_context(self, parcel: int) -> str:
        return self.property_context(parcel, name=f"neighbor property ({parcel})")


__all__ = [
    "render_property_context",
    "render_neighborhood_context",
    "ContextRenderer",
]
