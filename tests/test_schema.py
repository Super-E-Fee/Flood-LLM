"""Unit tests for the data-format contract (floodllm.schema)."""

from __future__ import annotations

import unittest

from floodllm import schema


class ColumnTest(unittest.TestCase):
    def test_level_accepts_only_0_to_3(self):
        column = schema.Column("c_level", "level")
        self.assertEqual(column.check("3")[0], 3)
        self.assertIsNone(column.check("4")[0])
        self.assertIsNone(column.check("-1")[0])
        self.assertIsNone(column.check("1.5")[0])

    def test_float_formatted_identifiers_are_accepted(self):
        # The BCC exports write SEGPAR as 26198033.000000000000000.
        self.assertEqual(schema._parse_int("26198033.000000000000000"), 26198033)
        self.assertEqual(schema._parse_int(26198033.0), 26198033)
        with self.assertRaises(ValueError):
            schema._parse_int("1.5")

    def test_range_checks(self):
        column = schema.Column("latitude", "float", minimum=-27.75, maximum=-27.0)
        self.assertIsNone(column.check("-28.0")[0])
        self.assertIsNone(column.check("-26.0")[0])
        self.assertAlmostEqual(column.check("-27.5")[0], -27.5)

    def test_optional_empty_is_allowed(self):
        optional = schema.Column("ID_ML", "int", required=False, minimum=0)
        self.assertEqual(optional.check(""), (None, None))
        required = schema.Column("SEGPAR", "id")
        self.assertIsNotNone(required.check("")[1])

    def test_flag_and_choice(self):
        flag = schema.Column("1974_flooded", "flag")
        self.assertIsNone(flag.check("2")[0])
        split = schema.Column("split", "str", choices=schema.SPLIT_VALUES)
        self.assertEqual(split.check(" Train ")[0], "train")
        self.assertIsNone(split.check("holdout")[0])


class MarkdownSpecTest(unittest.TestCase):
    def test_every_column_is_documented(self):
        text = schema.render_markdown_spec()
        for spec in schema.FILES:
            self.assertIn(f"`{spec.filename}`", text)
            for column in spec.columns:
                self.assertIn(f"`{column.name}`", text)

    def test_flood_order_matches_labels(self):
        self.assertEqual(schema.FLOOD_TYPES, ("creek", "river", "storm", "overland"))
        self.assertEqual([schema.LEVEL_COLUMN[f] for f in schema.FLOOD_TYPES],
                         ["c_level", "r_level", "s_level", "o_level"])


if __name__ == "__main__":
    unittest.main()
