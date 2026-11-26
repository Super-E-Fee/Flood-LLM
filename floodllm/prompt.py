"""Prompt templates and the ``$[creek, river, storm, overland]$`` output protocol.

The templates follow the prompt specification of the paper with three
deliberate wording clean-ups, all listed in ``docs/PROMPTS.md``:

* "Overflow flood" became "Overland flow flood" so the prompt matches the paper's
  terminology (Section 2.2.4) and the label order;
* the stray double spaces of the f-string concatenation are removed;
* the answer format is the paper's ``$[...]$`` delimiter (Eq. 30).

Two target styles are supported:

``answer``
    Assistant reply is only ``$[c, r, s, o]$`` -- the format of Eq. (30) and the
    safest target when every sample has a label.

``cot``
    Assistant reply is a short reasoning paragraph followed by
    ``Final Output: $[c, r, s, o]$``, matching Figure 9 ("masked thinking") and
    Box 1 of the paper.  This style needs a ``reasoning`` field per sample; see
    :func:`floodllm.dataset.build_samples`.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from .schema import FLOOD_TYPES, LEVEL_MAX, LEVEL_MIN

LEVEL_LIST_PLACEHOLDER = "$[creek_risk, river_risk, stormtide_risk, overland_risk]$"

# --------------------------------------------------------------------------- #
# Prompt templates
# --------------------------------------------------------------------------- #

RUBRIC = (
    "Analyze the provided <context> about the target property and its neighboring "
    "areas to assess flood risk levels. For each flood type below, assign a threat "
    "level from {0, 1, 2, 3} where:\n"
    "0 = Virtually no threat\n"
    "1 = Low threat possibility\n"
    "2 = Moderate threat possibility\n"
    "3 = Extremely high threat possibility\n"
    "\n"
    "Evaluate these specific flood types:\n"
    "1. Creek flood (from small waterways/tributaries)\n"
    "2. River flood (from major river systems)\n"
    "3. Storm tide flood (coastal surge from storms/hurricanes)\n"
    "4. Overland flow flood (inland flooding from overwhelmed drainage)\n"
)

INSTRUCTION_ANSWER = (
    RUBRIC
    + "\n"
    "Output ONLY this formatted list without any additional text or explanations: "
    + LEVEL_LIST_PLACEHOLDER
    + "\n\n<context>\n{context}\n</context>"
)

INSTRUCTION_COT = (
    RUBRIC
    + "\n"
    "First reason briefly about each of the four flood types, citing the relevant "
    "facts from the context (elevation, historical flood records, nearby waterways, "
    "gullies, pipes and neighboring properties). Then end with a single line in "
    "exactly this format:\n"
    "Final Output: $[creek_risk, river_risk, stormtide_risk, overland_risk]$\n"
    "where each value is an integer in {0, 1, 2, 3}, in the order creek, river, "
    "storm tide, overland flow.\n\n<context>\n{context}\n</context>"
)

TARGET_STYLES = ("answer", "cot")


def build_instruction(context: str, style: str = "answer") -> str:
    """Render the user turn for one property."""
    if style not in TARGET_STYLES:
        raise ValueError(f"style must be one of {TARGET_STYLES}, got {style!r}")
    template = INSTRUCTION_ANSWER if style == "answer" else INSTRUCTION_COT
    # Plain replacement: the rubric itself contains literal braces ("{0, 1, 2, 3}").
    return template.replace("{context}", context.strip())


def format_levels(levels: Sequence[int]) -> str:
    """``[0, 3, 0, 2]`` -> ``'$[0, 3, 0, 2]$'`` (the exact training target)."""
    values = list(levels)
    if len(values) != len(FLOOD_TYPES):
        raise ValueError(f"expected {len(FLOOD_TYPES)} levels, got {len(values)}")
    for value in values:
        if not (LEVEL_MIN <= int(value) <= LEVEL_MAX):
            raise ValueError(f"level {value!r} outside {LEVEL_MIN}..{LEVEL_MAX}")
    return "$[" + ", ".join(str(int(v)) for v in values) + "]$"


def format_reasoning_target(reasoning: str, levels: Sequence[int]) -> str:
    """Assistant turn for the ``cot`` style."""
    body = reasoning.strip()
    return f"{body}\n\nFinal Output: {format_levels(levels)}"


# --------------------------------------------------------------------------- #
# Parsing model output
# --------------------------------------------------------------------------- #

_DOLLAR_LIST = re.compile(r"\$\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\s*\$")
_BARE_LIST = re.compile(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]")
_SINGLE_INT = re.compile(r"(?<![\d.])(-?\d+)(?![\d.])")


def extract_levels(text: str, *, lenient: bool = False) -> Optional[List[int]]:
    """Parse a four-level vector from free-form model output.

    **Strict mode (default).** Only the canonical ``$[c, r, s, o]$`` delimiter is
    accepted, exactly as Eq. (30) specifies: an output without that delimiter has
    no extractable estimate and is therefore *invalid*, not merely wrong.  This is
    the behaviour that produced the valid-output ratios in Table 4.

    **Lenient mode** (``lenient=True``) additionally accepts

    1. a bare ``[c, r, s, o]`` list, e.g. the ``Final Output: [0, 2, 0, 1]``
       form shown in Box 1 of the paper, and
    2. four integers after a ``Final Output`` marker.

    It is meant for diagnosing a checkpoint that ignores the delimiter, not for
    reporting numbers: mixing the two definitions changes the valid-output ratio.

    Inside a pattern the *last* match wins (models sometimes revise themselves).
    """
    if not text:
        return None

    for pattern in (_DOLLAR_LIST, _BARE_LIST):
        if pattern is _BARE_LIST and not lenient:
            break
        matches = list(pattern.finditer(text))
        if matches:
            last = matches[-1]
            values = [int(g) for g in last.groups()]
            if all(LEVEL_MIN <= v <= LEVEL_MAX for v in values):
                return values
            # A syntactically correct list with an out-of-range value is invalid.
            return None

    if lenient:
        marker = text.lower().rfind("final output")
        if marker != -1:
            tail = text[marker:]
            numbers = [int(m.group(1)) for m in _SINGLE_INT.finditer(tail)][:4]
            if len(numbers) == 4 and all(LEVEL_MIN <= v <= LEVEL_MAX for v in numbers):
                return numbers
    return None


def outcome_category(prediction: Optional[Sequence[int]], label: Sequence[int]) -> str:
    """Classify one prediction for the error analysis of the paper.

    * ``exact``          -- all four levels match;
    * ``presence_ok``    -- flood/no-flood correct for all four types, levels differ;
    * ``presence_error`` -- at least one flood/no-flood decision is wrong;
    * ``invalid``        -- no parsable vector.
    """
    if prediction is None:
        return "invalid"
    if list(prediction) == list(label):
        return "exact"
    presence_ok = all((p > 0) == (t > 0) for p, t in zip(prediction, label))
    return "presence_ok" if presence_ok else "presence_error"


__all__ = [
    "RUBRIC", "INSTRUCTION_ANSWER", "INSTRUCTION_COT", "TARGET_STYLES",
    "build_instruction", "format_levels", "format_reasoning_target",
    "extract_levels", "outcome_category",
]
