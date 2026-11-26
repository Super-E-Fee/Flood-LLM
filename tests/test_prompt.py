"""Tests for the prompt protocol ($[creek, river, storm, overland]$)."""

from __future__ import annotations

import unittest

from floodllm import prompt


class FormatTest(unittest.TestCase):
    def test_format_matches_paper_contract(self):
        # train_samples.py did: answer = "$" + str(level_list) + "$"
        self.assertEqual(prompt.format_levels([0, 3, 0, 2]), "$[0, 3, 0, 2]$")

    def test_format_rejects_wrong_length_or_range(self):
        with self.assertRaises(ValueError):
            prompt.format_levels([0, 1, 2])
        with self.assertRaises(ValueError):
            prompt.format_levels([0, 1, 2, 4])


class ExtractTest(unittest.TestCase):
    def test_canonical(self):
        self.assertEqual(prompt.extract_levels("$[0, 3, 0, 2]$"), [0, 3, 0, 2])

    def test_with_surrounding_text(self):
        text = "The property is at risk.\nFinal Output: $[1, 0, 2, 3]$"
        self.assertEqual(prompt.extract_levels(text), [1, 0, 2, 3])

    def test_bare_list_is_invalid_by_default(self):
        # Eq. (30): only output between "$[" and "]$" may be extracted.
        self.assertIsNone(prompt.extract_levels("answer: [1, 1, 0, 0]"))
        self.assertEqual(prompt.extract_levels("answer: [1, 1, 0, 0]", lenient=True), [1, 1, 0, 0])

    def test_final_output_marker_requires_lenient(self):
        text = "Final Output: [0, 2, 0, 1]"
        self.assertIsNone(prompt.extract_levels(text))
        self.assertEqual(prompt.extract_levels(text, lenient=True), [0, 2, 0, 1])

    def test_lenient_still_needs_four_valid_numbers(self):
        self.assertIsNone(prompt.extract_levels("Final Output: [0, 2, 0]", lenient=True))
        self.assertIsNone(prompt.extract_levels("Final Output: [0, 9, 0, 1]", lenient=True))

    def test_invalid_values_are_invalid(self):
        self.assertIsNone(prompt.extract_levels("$[0, 4, 0, 0]$"))
        self.assertIsNone(prompt.extract_levels("$[0, 1, 2]$"))
        self.assertIsNone(prompt.extract_levels(""))
        self.assertIsNone(prompt.extract_levels("I cannot answer."))

    def test_last_vector_wins(self):
        text = "$[0, 0, 0, 0]$ ... revised: $[1, 1, 1, 1]$"
        self.assertEqual(prompt.extract_levels(text), [1, 1, 1, 1])


class InstructionTest(unittest.TestCase):
    def test_answer_style_contains_contract(self):
        text = prompt.build_instruction("<ctx>", style="answer")
        self.assertIn("$[creek_risk, river_risk, stormtide_risk, overland_risk]$", text)
        self.assertIn("<context>", text)
        self.assertIn("{0, 1, 2, 3}", text)  # literal braces must survive

    def test_cot_style_asks_for_final_line(self):
        text = prompt.build_instruction("<ctx>", style="cot")
        self.assertIn("Final Output: $[", text)

    def test_unknown_style(self):
        with self.assertRaises(ValueError):
            prompt.build_instruction("x", style="thinking")


class CategoryTest(unittest.TestCase):
    def test_outcome_categories(self):
        self.assertEqual(prompt.outcome_category([0, 1, 2, 3], [0, 1, 2, 3]), "exact")
        self.assertEqual(prompt.outcome_category([2, 1, 2, 3], [1, 1, 2, 3]), "presence_ok")
        self.assertEqual(prompt.outcome_category([1, 0, 2, 3], [0, 1, 2, 3]), "presence_error")
        self.assertEqual(prompt.outcome_category(None, [0, 1, 2, 3]), "invalid")


if __name__ == "__main__":
    unittest.main()
