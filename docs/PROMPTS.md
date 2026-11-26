# Prompts and output protocol

Three strings define the interface between the agents and the model:

1. the **system/user prompt** (`prompt_estimate`, Eq. 29),
2. the **context** it embeds (`Rela(e) ⊕ D_max(e)`),
3. the **answer format** the parser expects (`$[...]$`, Eq. 30).

All of them live in code: `floodllm/prompt.py` and `floodllm/context.py`.

## 1. Prompt

The rubric is fixed by the paper (Section 2.4.3) with the following wording
choices:

| choice | this repository | why |
| --- | --- | --- |
| name of the fourth hazard | `Overland flow flood (...)` | the paper calls it overland flow (Section 2.2.4); label order is creek, river, storm tide, overland |
| placeholder in the output list | `overland_risk` | same reason |
| whitespace | single spaces | cosmetic, tokenisation only |
| template | `INSTRUCTION_ANSWER` / `INSTRUCTION_COT` | `cot` renders the Box 1 style, used for inference experiments only |

The full `answer`-style prompt:

```text
Analyze the provided <context> about the target property and its neighboring areas to assess flood risk levels. For each flood type below, assign a threat level from {0, 1, 2, 3} where:
0 = Virtually no threat
1 = Low threat possibility
2 = Moderate threat possibility
3 = Extremely high threat possibility

Evaluate these specific flood types:
1. Creek flood (from small waterways/tributaries)
2. River flood (from major river systems)
3. Storm tide flood (coastal surge from storms/hurricanes)
4. Overland flow flood (inland flooding from overwhelmed drainage)

Output ONLY this formatted list without any additional text or explanations: $[creek_risk, river_risk, stormtide_risk, overland_risk]$

<context>
...
</context>
```

The `cot`-style prompt replaces the last instruction with a request to reason
first and finish with `Final Output: $[creek_risk, river_risk, stormtide_risk,
overland_risk]$`, which is the shape of the model output in the paper's Box 1.

## 2. Context

```
the target property profile
the target property Coordinates: lat = -27.480502°, lon = 153.064738°, ground elevation = 10.043 m (AHD).

the target property Flood-experience summary
- 1974 flood reached the target property.
- 2011 flood did not reach the target property.
- 2022 flood reached the target property.

the target property Drainage setting
- Gullies nearby the target property: 1 [P120290 (7.4 m)].
- Storm-water from these gullies is conveyed into the following pipes: [name: P120053, type: RCBC, width: 450, start from (153.0239, -27.4702) end at (153.0244, -27.4698), distance 3.1 m].
- Open waterways (potential upstream inflow) within 100 m of the target property: [name: Enoggera Creek, start from (153.0241, -27.4701) end at (153.0255, -27.4693), distance 41.2 m].
- Shortest horizontal distance of the target property to the nearest coastline: 20392.1 m.

The target property has the following neighboring properties:
Total 8 described neighbors (out of 9 adjacent parcels).
Their information is as follows:
neighbor property (18681111):
neighbor property (18681111) profile
...
neighbor property (26198031):
neighbor property (26198031) is similar to neighbor property (18681111).
```

The neighbourhood block implements Eq. (21)-(24): at most `k` (default 8)
neighbours keep their full description; every other neighbour is replaced by the
one-line "is similar to" sentence, mapped to its nearest selected neighbour in
embedding space. Set `--k 0` to drop the whole block (ablation "-Neighbour" of the
parameter analysis).

## 3. Output contract

The assistant turn must end with a four-integer vector in fixed order:

```
$[creek, river, storm, overland]$
```

`0` = no exposure, `1` = low, `2` = medium, `3` = high. The training target is
`$[0, 3, 0, 2]$`, including the spaces after the commas.

> Box 1 of the paper prints `Final Output: [0, 2, 0, 1]` *without* the dollar
> signs. That is treated as a typeset rendering of the same answer rather than a
> different protocol: the delimiter required by Eq. (30) is `$[` … `]$`.

The parser is **strict by default**, exactly like `f_mask` in Eq. (30): only text
between `$[` and `]$` counts as an output. Anything else is *invalid*, which is
what the valid-output ratios of Table 4 measure.

| input | parsed (default) | parsed with `--lenient` |
| --- | --- | --- |
| `$[0, 3, 0, 2]$` | `[0, 3, 0, 2]` | `[0, 3, 0, 2]` |
| `Reasoning... Final Output: $[1, 0, 2, 3]$` | `[1, 0, 2, 3]` (last match wins) | same |
| `Reasoning... Final Output: [1, 0, 2, 3]` | `None` | `[1, 0, 2, 3]` |
| `$[0, 4, 0, 2]$` | `None` (out of range, Eq. 30) | `None` |
| `no idea` | `None` | `None` |

`None` means "invalid output": the sample is excluded from accuracy but counted in
the *valid output ratio*, exactly like `f_mask` returning `None` in Eq. (30).
`--lenient` exists only to diagnose a checkpoint that ignores the delimiter; using
it to report numbers makes them incomparable with the paper.

### Why the parser reads integers

A tempting shortcut is to delete the commas and index the remaining characters.
That works only while every level is a single digit and the separator is exactly
`", "`; any formatting change silently shifts the columns. `extract_levels` parses
integers instead, and `tests/test_prompt.py` pins the cases.

## 4. Choosing `--style`

| | `answer` (default, and what the paper trains) | `cot` (inference experiments only) |
| --- | --- | --- |
| target | `$[0, 3, 0, 2]$` | `reasoning...\n\nFinal Output: $[0, 3, 0, 2]$` |
| matches the paper's target format | yes | no |
| trained on reasoning | no | yes, unless you mask it |
| extra data needed | none | a `reasoning` field per parcel |

The reasoning span is **not** trained: training is answer-only, and `--style
cot` without `--reasoning` is refused rather than silently downgraded. The chain-of-thought in the paper's Box 1 is the model's
own reasoning at inference (Qwen3 native thinking), not a supervised target.

`--eval-style cot` is still available: it builds the *test* prompts with the
reasoning instruction while the model was trained only on answers. Use it only if
you are studying that mismatch; the reported numbers come from the default.
