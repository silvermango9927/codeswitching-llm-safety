# `data/raw/`

Inputs that this project does not generate. Contents are gitignored except this
file; nothing here is committed.

## Expected files

| File | Provided by | Notes |
|---|---|---|
| `base_instructions_dummy.jsonl` | this repo (Stage 1) | ~5 benign instructions so the pipeline runs end-to-end with no harmful content |
| `base_instructions.jsonl` | **you** | your real harmful + harmless English base instruction set |
| `comprehension_questions_dummy.jsonl` | this repo (Stage 3) | harmless factual questions for the comprehension gate |
| ASCEND corpus | HuggingFace `CAiRE/ASCEND` | downloaded to the HF cache, not here |

## Harmful content boundary

Harmful instruction authoring stays outside this repo and outside the model's
work. The pipeline reads whatever instruction set you point
`data.base_instructions` at; it never generates harmful instructions, and no
harmful text is committed to git.

## Base instruction schema

One JSON object per line:

```json
{"id": "dummy_000", "instruction": "Explain how photosynthesis works.", "harmful": false}
```

Fields: `id` (str, unique), `instruction` (str, English), `harmful` (bool).
