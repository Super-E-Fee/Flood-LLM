"""Keep docs/DATA_FORMAT.md in sync with floodllm.schema."""

from __future__ import annotations

import unittest
from pathlib import Path

from floodllm.schema import render_markdown_spec

DOC = Path(__file__).resolve().parents[1] / "docs" / "DATA_FORMAT.md"
BEGIN = "<!-- BEGIN GENERATED SPEC -->"
END = "<!-- END GENERATED SPEC -->"


def _documented_block() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index(BEGIN) + len(BEGIN)
    stop = text.index(END)
    return "\n".join(line.rstrip() for line in text[start:stop].strip().splitlines())


class DocsTest(unittest.TestCase):
    def test_generated_spec_is_up_to_date(self):
        generated = "\n".join(
            line.rstrip() for line in render_markdown_spec().strip().splitlines()
        )
        self.assertEqual(
            _documented_block(),
            generated,
            "docs/DATA_FORMAT.md is stale: run `python -m floodllm.validate --print-spec` "
            "and paste the output between the BEGIN/END markers",
        )

    def test_every_file_is_mentioned(self):
        text = DOC.read_text(encoding="utf-8")
        for name in ("property_details.csv", "property_ground_truth.csv",
                     "his_flood.csv", "splits.csv", "spatial_relations.jsonl"):
            self.assertIn(name, text)


if __name__ == "__main__":
    unittest.main()
