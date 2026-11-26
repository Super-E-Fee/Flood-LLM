"""Score LLaMA-Factory predictions against the council flood-risk labels.

LLaMA-Factory's ``--do_predict`` writes ``generated_predictions.jsonl`` with
``prompt``, ``predict`` and ``label`` fields; this script parses the ``$[...]$``
vector out of both, then reports the paper's metrics:

    python -m floodllm.evaluate --predictions outputs/flood_llm/generated_predictions.jsonl

The parser reads the integers, it does not slice characters: a character-based
extraction silently shifts columns as soon as a level is written with more than
one digit, or the separator is not exactly ``, ``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .io_utils import read_jsonl, write_json
from .metrics import (
    N_CLASSES,
    affected_property_area,
    evaluate_all,
    format_ratio,
    exact_match_rate,
    format_markdown,
)
from .prompt import extract_levels, outcome_category
from .schema import FLOOD_DISPLAY, FLOOD_TYPES

PREDICTION_FIELDS = ("predict", "prediction", "output", "response")
LABEL_FIELDS = ("label", "target", "ground_truth")

PARCEL_FIELDS = ("parcel", "SEGPAR", "property_id", "id")


def _first_present(row: Dict[str, Any], names: Sequence[str]) -> Optional[Any]:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def load_predictions(
    path: Path, *, lenient: bool = False
) -> Tuple[List[Optional[List[int]]], List[List[int]], List[Optional[int]]]:
    """Return ``(parsed_predictions, parsed_labels, parcel_ids)``.

    Model outputs are parsed strictly (``$[...]$`` only, Eq. 30) unless
    ``lenient`` is set.  Labels are always parsed leniently: they are ground truth
    copied from our own builder, so a missing delimiter is not a model error.
    """
    predictions: List[Optional[List[int]]] = []
    labels: List[List[int]] = []
    parcels: List[Optional[int]] = []
    for line_no, row in read_jsonl(path):
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        raw_prediction = _first_present(row, PREDICTION_FIELDS)
        raw_label = _first_present(row, LABEL_FIELDS)
        if raw_label is None:
            raise ValueError(
                f"{path}:{line_no}: no label field (looked for {list(LABEL_FIELDS)}). "
                "Use --do_predict so LLaMA-Factory keeps the label column, or pass --labels."
            )
        parsed_label = extract_levels(str(raw_label), lenient=True)
        if parsed_label is None:
            raise ValueError(f"{path}:{line_no}: label {raw_label!r} is not a 4-level vector")
        predictions.append(
            None if raw_prediction is None
            else extract_levels(str(raw_prediction), lenient=lenient)
        )
        labels.append(parsed_label)
        parcel = _first_present(row, PARCEL_FIELDS)
        try:
            parcels.append(None if parcel is None else int(parcel))
        except (TypeError, ValueError):
            parcels.append(None)
    if not labels:
        raise ValueError(f"{path}: no prediction rows")
    return predictions, labels, parcels


def write_markdown_report(
    results,
    *,
    exact_rate: float,
    categories: Dict[str, int],
    out_path: Path,
    title: str,
    apa: Optional[Dict[str, Dict[int, float]]] = None,
) -> None:
    lines = [f"# {title}", "", "## Summary", "", format_markdown(results), ""]

    lines += ["## Output validity", "", "| category | samples | share |", "| --- | --- | --- |"]
    total = sum(categories.values()) or 1
    for name, count in categories.items():
        lines.append(f"| {name} | {count} | {count / total * 100:.2f}% |")
    lines += ["", f"Exact four-level match rate: **{exact_rate * 100:.2f}%**", ""]

    for flood in FLOOD_TYPES:
        metrics = results[flood]
        lines += [f"## {FLOOD_DISPLAY[flood]}", "", "|              | " + " | ".join(
            f"actual {a}" for a in range(N_CLASSES)) + " | pred total |",
            "| --- | " + " | ".join("---" for _ in range(N_CLASSES)) + " | --- |"]
        for predicted in range(N_CLASSES):
            cells = " | ".join(str(metrics.confusion.counts[predicted][a]) for a in range(N_CLASSES))
            lines.append(f"| pred {predicted} | {cells} | {metrics.confusion.predicted_support(predicted)} |")
        totals = " | ".join(str(metrics.confusion.support(a)) for a in range(N_CLASSES))
        lines.append(f"| actual total | {totals} | {metrics.confusion.total} |")
        lines.append("")

    if apa:
        lines += ["## Affected property area (m²)", ""]
        lines.append("| flood type | " + " | ".join(f"level {l}" for l in range(N_CLASSES)) + " | invalid |")
        lines.append("| --- | " + " | ".join("---" for _ in range(N_CLASSES + 1)) + " |")
        for flood, per_level in apa.items():
            cells = " | ".join(f"{per_level.get(level, 0.0):,.0f}" for level in range(N_CLASSES))
            lines.append(f"| {FLOOD_DISPLAY[flood]} | {cells} | {per_level.get(-1, 0.0):,.0f} |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m floodllm.evaluate",
        description="Evaluate generated flood-risk predictions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--predictions", type=Path, required=True,
                        help="generated_predictions.jsonl from LLaMA-Factory --do_predict")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--title", default="Flood-LLM evaluation")
    parser.add_argument("--area-csv", type=Path, default=None,
                        help="property_details.csv, enables the Affected Property Area table")
    parser.add_argument("--json", action="store_true", help="also write <out-dir>/metrics.json")
    parser.add_argument("--lenient", action="store_true",
                        help="also count bare [c, r, s, o] lists as valid outputs "
                             "(diagnostics only: it changes the valid-output ratio of Table 4)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.lenient:
        print("warning: --lenient does not follow Eq. (30); valid-output ratios will not be "
              "comparable with the paper", file=sys.stderr)

    try:
        predictions, labels, parcels = load_predictions(args.predictions, lenient=args.lenient)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    results = evaluate_all(predictions, labels)
    exact_rate = exact_match_rate(predictions, labels)

    categories: Dict[str, int] = {name: 0 for name in
                                  ("exact", "presence_ok", "presence_error", "invalid")}
    for prediction, label in zip(predictions, labels):
        categories[outcome_category(prediction, label)] += 1

    apa: Optional[Dict[str, Dict[int, float]]] = None
    if args.area_csv is not None:
        areas = _load_areas(args.area_csv)
        if any(p is None for p in parcels):
            print("warning: prediction file has no parcel ids; skipping A.P.A.", file=sys.stderr)
        else:
            apa = {}
            for index, flood in enumerate(FLOOD_TYPES):
                apa[flood] = affected_property_area(
                    predictions, [areas.get(p, 0.0) for p in parcels], index
                )

    print(format_markdown(results))
    print()
    print("valid output ratio / conditional accuracy:")
    for flood, metrics in results.items():
        print(f"  {FLOOD_DISPLAY[flood]:20s} valid={format_ratio(metrics.valid_ratio)}  "
              f"acc={format_ratio(metrics.accuracy)}  presence={format_ratio(metrics.presence_accuracy)}")
    print(f"  exact four-level match: {exact_rate * 100:.2f}%")

    out_dir = Path(args.out_dir)
    write_markdown_report(
        results, exact_rate=exact_rate, categories=categories,
        out_path=out_dir / "report.md", title=args.title, apa=apa,
    )
    payload = {
        "predictions": str(args.predictions),
        "n": len(labels),
        "exact_match_rate": exact_rate,
        "categories": categories,
        "per_flood": {flood: metrics.to_dict() for flood, metrics in results.items()},
    }
    if apa:
        payload["affected_property_area_m2"] = {
            flood: {str(k): v for k, v in per_level.items()} for flood, per_level in apa.items()
        }
    write_json(out_dir / ("metrics.json"), payload)
    print(f"\nreport written to {out_dir / 'report.md'}")
    return 0


def _load_areas(path: Path) -> Dict[int, float]:
    from .io_utils import iter_dict_rows

    areas: Dict[int, float] = {}
    for _, row in iter_dict_rows(path):
        try:
            parcel = int(float(row["SEGPAR"]))
        except (KeyError, TypeError, ValueError):
            continue
        try:
            areas[parcel] = float(row.get("SHAPE_Area") or 0.0)
        except ValueError:
            areas[parcel] = 0.0
    return areas


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
