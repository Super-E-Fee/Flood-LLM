"""Merge the generated dataset registry into the installed LLaMA-Factory.

LLaMA-Factory only reads dataset entries from ``<its package>/data/dataset_info.json``.
``floodllm.dataset`` writes a fragment with absolute file names; this script merges
that fragment into the installed registry (creating a ``.bak`` first) so

    llamafactory-cli train configs/lora_qwen3_1_7b_instruct.yaml

finds ``flood_llm_train`` / ``flood_llm_test``.

Usage::

    python tools/install_dataset_info.py --fragment data/generated/dataset_info.json
    python tools/install_dataset_info.py --fragment ... --print   # only show the target
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence


def llamafactory_data_dir() -> Path:
    try:
        import llamafactory  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on the user's env
        raise SystemExit(
            "error: LLaMA-Factory is not installed in this interpreter "
            "(pip install llamafactory)"
        ) from exc
    package = Path(llamafactory.__file__).resolve().parent
    data_dir = package.parent.parent / "data"  # <site-packages>/llamafactory -> site-packages
    if not data_dir.is_dir():
        data_dir = package / "data"
    if not data_dir.is_dir():
        raise SystemExit(f"error: could not locate LLaMA-Factory's data directory (tried {data_dir})")
    return data_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fragment", type=Path, required=True,
                        help="dataset_info.json produced by python -m floodllm.dataset")
    parser.add_argument("--target", type=Path, default=None,
                        help="override the destination registry (default: the installed one)")
    parser.add_argument("--print", action="store_true", help="print the destination and exit")
    args = parser.parse_args(argv)

    if args.target is None:
        target = llamafactory_data_dir() / "dataset_info.json"
    else:
        target = args.target

    if args.print:
        print(target)
        return 0

    fragment = json.loads(Path(args.fragment).read_text(encoding="utf-8"))
    existing = {}
    if target.is_file():
        existing = json.loads(target.read_text(encoding="utf-8"))
        backup = target.with_suffix(".json.bak")
        shutil.copy2(target, backup)
        print(f"backup written to {backup}")

    collisions = sorted(set(existing) & set(fragment))
    existing.update(fragment)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"merged {len(fragment)} dataset(s) into {target}")
    if collisions:
        print(f"warning: overwritten existing keys: {', '.join(collisions)}", file=sys.stderr)
    for key, value in fragment.items():
        print(f"  {key}: {value['file_name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
