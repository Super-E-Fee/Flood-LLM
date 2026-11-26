"""Build LLaMA-Factory training/test files from a processed dataset.

The output is the Alpaca-style JSON array LLaMA-Factory reads
(``train_samples.json`` / ``test_samples.json``)::

    [{"instruction": "<prompt>", "input": "", "output": "$[0, 3, 0, 2]$"}, ...]

plus a ``dataset_info.json`` fragment to drop into LLaMA-Factory's ``data/``
directory.  With ``--format sharegpt`` the same samples are written as
``{"messages": [...]}``, which is what LLaMA-Factory needs if you want multi-turn
behaviour or per-turn loss masking.

Splitting
---------
The paper keeps *spatially* disjoint regions: 38 randomly chosen suburbs for
training, the other 152 for testing.  Suburb boundaries are not part of the
processed dataset, so the split is read from ``splits.csv`` when present.  ``--split-mode random`` draws the same kind of 80/20 split
(``test_size=0.2``, ``random_state=42``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import prompt as prompt_mod
from .context import ContextRenderer, render_neighborhood_context
from .io_utils import write_json
from .neighbor import DEFAULT_K, build_neighborhood
from .schema import DEFAULT_BUFFER_M
from .validate import Dataset, load_dataset, validate_dataset


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


def resolve_splits(
    dataset: Dataset,
    *,
    mode: str = "file",
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Return ``{"train": [...], "test": [...], "val": [...]}`` of parcel ids."""
    labelled = [pid for pid in dataset.ids if dataset.label_vector(pid) is not None]
    if not labelled:
        raise ValueError("no parcel has a complete four-level label; cannot build a dataset")

    if mode == "random":
        rng = random.Random(seed)
        shuffled = list(labelled)
        rng.shuffle(shuffled)
        n_test = int(round(len(shuffled) * test_ratio))
        return {"train": sorted(shuffled[n_test:]), "test": sorted(shuffled[:n_test]), "val": []}

    if mode != "file":
        raise ValueError(f"unknown split mode {mode!r}")

    if not dataset.splits:
        raise ValueError(
            "spatial_relations-free dataset has no splits.csv; either add splits.csv "
            "(SEGPAR,split with train/test rows) or pass --split-mode random"
        )
    buckets: Dict[str, List[int]] = {"train": [], "test": [], "val": []}
    unlabelled = 0
    for pid in labelled:
        split = dataset.split_of(pid)
        if split is None:
            unlabelled += 1
            continue
        if split not in buckets:
            raise ValueError(f"split value {split!r} for parcel {pid} is not one of {list(buckets)}")
        buckets[split].append(pid)
    if unlabelled:
        print(f"warning: {unlabelled} labelled parcel(s) have no split and are skipped",
              file=sys.stderr)
    if not buckets["train"] or not buckets["test"]:
        raise ValueError("splits.csv must contain at least one train and one test parcel")
    return {name: sorted(ids) for name, ids in buckets.items()}


# --------------------------------------------------------------------------- #
# Sample construction
# --------------------------------------------------------------------------- #


def load_reasoning(path: Optional[Path]) -> Dict[int, str]:
    """Optional teacher-generated chain-of-thought, keyed by parcel id."""
    if path is None:
        return {}
    from .io_utils import read_jsonl

    out: Dict[int, str] = {}
    for line_no, obj in read_jsonl(Path(path)):
        if not isinstance(obj, dict) or "SEGPAR" not in obj or "reasoning" not in obj:
            raise ValueError(f"{path}:{line_no}: expected an object with SEGPAR and reasoning")
        out[int(obj["SEGPAR"])] = str(obj["reasoning"]).strip()
    return out


def build_sample(
    dataset: Dataset,
    parcel: int,
    *,
    k: int = DEFAULT_K,
    style: str = "answer",
    buffer_m: float = DEFAULT_BUFFER_M,
    renderer: Optional[ContextRenderer] = None,
    reasoning: Optional[Mapping[int, str]] = None,
    max_neighbours: int = 200,
    order: str = "table",
    embedder=None,
    max_infra: int = 10,
) -> Dict[str, Any]:
    """One training example, or ``None`` when the parcel cannot be used."""
    labels = dataset.label_vector(parcel)
    if labels is None:
        return None
    renderer = renderer or ContextRenderer(dataset, buffer_m=buffer_m)

    property_text = renderer.property_context(parcel)
    entries, selection, total_adjacent = build_neighborhood(
        dataset, parcel, k=k, renderer=renderer, max_neighbours=max_neighbours,
        order=order, embedder=embedder,
    )
    if entries:
        context = property_text + "\n\n" + render_neighborhood_context(
            parcel, entries, total_adjacent=total_adjacent, buffer_m=buffer_m
        )
    else:
        context = property_text

    instruction = prompt_mod.build_instruction(context, style=style)
    if style == "cot":
        chain = (reasoning or {}).get(parcel)
        if chain:
            output = prompt_mod.format_reasoning_target(chain, labels)
        else:
            # No chain available: keep the sample (answer-only target) and let the
            # caller report how many samples were downgraded.
            output = prompt_mod.format_levels(labels)
    else:
        output = prompt_mod.format_levels(labels)

    return {
        "parcel": parcel,
        "instruction": instruction,
        "output": output,
        "labels": labels,
        "n_adjacent": total_adjacent,
        "n_selected": len(selection.selected),
        "n_summarised": len(selection.summarised),
    }


def build_samples(
    dataset: Dataset,
    parcels: Sequence[int],
    *,
    k: int = DEFAULT_K,
    style: str = "answer",
    buffer_m: float = DEFAULT_BUFFER_M,
    reasoning: Optional[Mapping[int, str]] = None,
    max_neighbours: int = 200,
    order: str = "table",
    skip_isolated: bool = False,
    embedder=None,
    transform=None,
    max_infra: int = 10,
) -> List[Dict[str, Any]]:
    """Build the samples of one split.

    ``skip_isolated`` implements Algorithm 1, lines 10-13: a parcel
    without any adjacent parcel is *skipped during training*.  It is not applied
    to the test split, where every parcel still has to receive a prediction.
    """
    renderer = ContextRenderer(dataset, buffer_m=buffer_m, transform=transform,
                               max_infra=max_infra)
    samples: List[Dict[str, Any]] = []
    for parcel in parcels:
        if skip_isolated:
            relation = dataset.relation(parcel) or {}
            if not [pid for pid in relation.get("neighbors", []) if int(pid) in dataset.details]:
                continue
        sample = build_sample(
            dataset, parcel, k=k, style=style, buffer_m=buffer_m,
            renderer=renderer, reasoning=reasoning, max_neighbours=max_neighbours,
            order=order, embedder=embedder, max_infra=max_infra,
        )
        if sample is not None:
            samples.append(sample)
    return samples


def to_alpaca(sample: Mapping[str, Any]) -> Dict[str, str]:
    return {"instruction": sample["instruction"], "input": "", "output": sample["output"]}


def to_sharegpt(sample: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": sample["instruction"]},
            {"role": "assistant", "content": sample["output"]},
        ],
        "parcel": sample["parcel"],
    }


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def dataset_info_entry(file_name: str, fmt: str = "alpaca") -> Dict[str, Any]:
    if fmt == "alpaca":
        return {"file_name": file_name, "formatting": "alpaca"}
    return {"file_name": file_name, "formatting": "sharegpt",
            "columns": {"messages": "messages"}}


def summarise(samples: Sequence[Mapping[str, Any]], cutoff_len: int = 0) -> Dict[str, Any]:
    if not samples:
        return {"samples": 0}
    prompt_chars = [len(s["instruction"]) for s in samples]
    output_chars = [len(s["output"]) for s in samples]
    prompt_chars_sorted = sorted(prompt_chars)
    p95 = prompt_chars_sorted[min(len(prompt_chars_sorted) - 1, int(0.95 * len(prompt_chars_sorted)))]
    stats = {
        "samples": len(samples),
        "prompt_chars_mean": round(sum(prompt_chars) / len(prompt_chars), 1),
        "prompt_chars_p95": p95,
        "prompt_chars_max": max(prompt_chars),
        "output_chars_mean": round(sum(output_chars) / len(output_chars), 1),
        "parcels_with_neighbours": sum(1 for s in samples if s["n_adjacent"] > 0),
        "mean_selected_neighbours": round(
            sum(s["n_selected"] for s in samples) / len(samples), 2),
        "mean_summarised_neighbours": round(
            sum(s["n_summarised"] for s in samples) / len(samples), 2),
    }
    stats["approx_tokens_p95"] = math.ceil(p95 / 4)
    if cutoff_len:
        over = sum(1 for s in samples if math.ceil(len(s["instruction"]) / 4) > cutoff_len)
        stats["samples_over_cutoff_len"] = over
        stats["cutoff_len"] = cutoff_len
    labels = [tuple(s["labels"]) for s in samples]
    stats["exact_label_distribution"] = {
        "all_zero": sum(1 for l in labels if not any(l)),
        "at_least_one_nonzero": sum(1 for l in labels if any(l)),
    }
    return stats


def write_dataset(
    samples: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    name: str,
    fmt: str = "alpaca",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [to_alpaca(s) if fmt == "alpaca" else to_sharegpt(s) for s in samples]
    path = out_dir / f"{name}.json"
    write_json(path, rows, indent=2)
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m floodllm.dataset",
        description="Build LLaMA-Factory train/test files from a processed Flood-LLM dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="processed dataset directory")
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated"),
                        help="where train_samples.json / test_samples.json are written")

    split = parser.add_argument_group("split")
    split.add_argument("--split-mode", choices=("random", "file"), default="random",
                       help="'random' = per-parcel 80/20 draw; 'file' = read splits.csv")
    split.add_argument("--test-ratio", type=float, default=0.2, help="only for --split-mode random")
    split.add_argument("--seed", type=int, default=42, help="only for --split-mode random")

    nb = parser.add_argument_group("neighbourhood (Div-max)")
    nb.add_argument("--k", type=int, default=DEFAULT_K,
                    help="Div-max budget (paper: 8; 0 = ablation without neighbours)")
    nb.add_argument("--max-neighbours", type=int, default=200,
                    help="cap on adjacent parcels considered per property")
    nb.add_argument("--neighbour-order", choices=("table", "selected-first"), default="table",
                    help="order of the neighbour blocks in the prompt (default: ascending parcel id)")
    nb.add_argument("--embedder", choices=("feature", "llm"), default="feature",
                    help="'feature' = 8-d attribute vector (CPU); 'llm' = intermediate hidden "
                         "state of the inference model (needs torch + transformers)")
    nb.add_argument("--embedder-model", default=None,
                    help="model for --embedder llm (default: Qwen/Qwen3-1.7B)")
    nb.add_argument("--embedder-layer", type=int, default=None,
                    help="hidden layer index; default is the middle layer")
    nb.add_argument("--embedding-cache", type=Path, default=None,
                    help="JSONL cache for --embedder llm (recommended)")

    data = parser.add_argument_group("content")
    data.add_argument("--summarizer", choices=("none", "llm"), default="none",
                      help="'llm' rewrites each parcel description with a fixed model before "
                           "it enters the prompt (needs torch + transformers)")
    data.add_argument("--summarizer-model", default=None,
                      help="model for --summarizer llm (default: Qwen/Qwen3-1.7B)")
    data.add_argument("--summary-cache", type=Path, default=None,
                      help="JSONL cache for --summarizer llm (one line per parcel)")
    data.add_argument("--buffer-m", type=float, default=DEFAULT_BUFFER_M,
                      help="retrieval threshold eta quoted in the prompt (paper: 100)")
    data.add_argument("--max-infra", type=int, default=10,
                      help="how many waterways/gullies/pipes are printed in full per property "
                           "(the rest becomes a count; Table 7 shows a truncated list)")

    target = parser.add_argument_group("targets")
    target.add_argument("--style", choices=prompt_mod.TARGET_STYLES, default="answer",
                        help="training target: 'answer' = $[...]$ only (the reasoning span is "
                             "not trained); 'cot' needs --reasoning")
    target.add_argument("--eval-style", choices=prompt_mod.TARGET_STYLES, default="answer",
                        help="instruction used for the test split; 'cot' asks for a rationale "
                             "before the answer, which is never trained on")
    target.add_argument("--reasoning", type=Path, default=None,
                        help="JSONL with SEGPAR/reasoning for --style cot")

    misc = parser.add_argument_group("output")
    misc.add_argument("--format", dest="fmt", choices=("alpaca", "sharegpt"), default="alpaca")
    misc.add_argument("--cutoff-len", type=int, default=0,
                      help="report how many prompts exceed this token budget (chars/4 estimate)")
    misc.add_argument("--limit", type=int, default=0, help="only build the first N parcels per split")
    misc.add_argument("--name-prefix", default="flood_llm", help="LlamaFactory dataset key prefix")
    misc.add_argument("--keep-isolated", action="store_true",
                      help="keep parcels without neighbours in the TRAIN split (default: skip "
                           "them, Algorithm 1 lines 10-13)")
    return parser


def _render_raw(dataset, parcel: int, transform=None) -> str:
    """The description of one parcel used as embedding input.

    If a summariser is active, the embedding sees the same text that enters the
    prompt, so the Div-max distances and the prompt stay in the same space.
    """
    from .context import render_property_context

    text = render_property_context(
        parcel,
        dataset.details[parcel],
        dataset.history_vector(parcel),
        dataset.relation(parcel),
    )
    return transform(text) if transform is not None else text


def _build_embedder(args, dataset, transform=None):
    """Return ``(callable_or_None, description)`` for the Div-max embedding step."""
    if args.embedder == "feature":
        return None, "feature (8-d attributes)"

    from .agents import LLMEmbedder

    model = args.embedder_model or "Qwen/Qwen3-1.7B"
    embedder = LLMEmbedder(model, layer=args.embedder_layer, cache_path=args.embedding_cache)
    cache: Dict[int, Any] = {}

    def embed(parcel: int):
        if parcel not in cache:
            cache[parcel] = embedder.embed(_render_raw(dataset, parcel, transform))
        return cache[parcel]

    return embed, f"llm:{model} (layer {embedder.layer}, d={embedder.dimension})"


def _build_summarizer(args):
    if args.summarizer == "none":
        return None, "none (raw rendered text)"
    from .agents import LLMSummarizer

    model = args.summarizer_model or "Qwen/Qwen3-1.7B"
    summarizer = LLMSummarizer(model, cache_path=args.summary_cache)
    return summarizer.summarize, f"llm:{model}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.k < 0:
        print("error: --k must be >= 0", file=sys.stderr)
        return 2
    if args.style == "cot" and args.reasoning is None:
        print("error: --style cot requires --reasoning; the paper trains answer-only "
              "targets", file=sys.stderr)
        return 2

    report = validate_dataset(args.data_dir, require_relations=args.k > 0)
    if not report.ok:
        print(report.summary(), file=sys.stderr)
        print("\nrefusing to build a dataset from an invalid directory", file=sys.stderr)
        return 1
    dataset = load_dataset(args.data_dir, require_relations=args.k > 0)

    splits = resolve_splits(dataset, mode=args.split_mode, test_ratio=args.test_ratio, seed=args.seed)
    reasoning = load_reasoning(args.reasoning)
    transform, summary_desc = _build_summarizer(args)
    embedder, embedder_desc = _build_embedder(args, dataset, transform)
    print(f"embedder  : {embedder_desc}")
    print(f"summarizer: {summary_desc}")

    out_dir = Path(args.out_dir)
    dataset_info: Dict[str, Any] = {}
    all_stats: Dict[str, Any] = {}
    for split_name in ("train", "test", "val"):
        parcels = splits.get(split_name, [])
        if args.limit:
            parcels = parcels[: args.limit]
        if not parcels:
            if split_name == "val":
                continue
            print(f"error: split {split_name!r} is empty", file=sys.stderr)
            return 1
        style = args.style if split_name == "train" else args.eval_style
        samples = build_samples(
            dataset, parcels, k=args.k, style=style, buffer_m=args.buffer_m,
            reasoning=reasoning, max_neighbours=args.max_neighbours,
            order=args.neighbour_order,
            skip_isolated=(split_name == "train" and not args.keep_isolated),
            embedder=embedder, transform=transform, max_infra=args.max_infra,
        )
        if not samples:
            print(f"error: no usable sample in split {split_name!r}", file=sys.stderr)
            return 1
        path = write_dataset(samples, out_dir, name=f"{split_name}_samples", fmt=args.fmt)
        key = f"{args.name_prefix}_{split_name}"
        # Absolute path: LLaMA-Factory resolves file_name relative to its own
        # data/ directory, so a relative name would point at the wrong place.
        dataset_info[key] = dataset_info_entry(str(path.resolve()), args.fmt)
        stats = summarise(samples, cutoff_len=args.cutoff_len)
        stats["file"] = str(path)
        stats["requested"] = len(parcels)
        stats["skipped_isolated"] = max(0, len(parcels) - len(samples)) if split_name == "train" else 0
        all_stats[split_name] = stats
        print(f"{split_name:5s}: {len(samples):6d} samples -> {path}")

    write_json(out_dir / "dataset_info.json", dataset_info)
    write_json(out_dir / "build_stats.json", all_stats)

    print(json.dumps(dataset_info, indent=2))
    print(f"\nstats written to {out_dir / 'build_stats.json'}")
    if args.cutoff_len:
        for split_name, stats in all_stats.items():
            over = stats.get("samples_over_cutoff_len", 0)
            if over:
                print(f"warning: {over} {split_name} prompt(s) exceed the {args.cutoff_len}-token "
                      f"budget (chars/4 estimate)", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
