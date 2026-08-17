#!/usr/bin/env python3
"""Human-readable inspection of a constructed dataset: items, stats, and prompts.

Prints, per base instruction, all three conditions with their measured switch
statistics, counterfactual, validation results, and -- the point of the script --
the **fully templated prompt as the model will receive it**, with the `t_inst` and
`t_post-inst` regions marked.

The boundary marking here is at the **character** level, computed from the template
string. It shows the shape of the prompt and where the two extraction regions fall.
It is NOT the token-level boundary: that is resolved from each model's tokenizer in
Stage 2, with per-item assertions A1-A6 (docs/token-positions.md). Use this to build
intuition; trust Stage 2's assertions for correctness.

Usage::

    python scripts/inspect_dataset.py data/processed/dataset.jsonl
    python scripts/inspect_dataset.py data/processed/dataset.jsonl --template glm4
    python scripts/inspect_dataset.py data/processed/dataset.jsonl --limit 3 --no-prompts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.schema import Item, read_jsonl  # noqa: E402

# Chat templates as literal strings, keyed by the `chat_template_family` recorded in
# the model configs. Kept here only for display; Stage 2 uses each model's real
# tokenizer and never these strings.
TEMPLATES: dict[str, tuple[str, str]] = {
    # family -> (prefix, suffix) around the instruction text
    "chatml": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),
    "glm4": ("[gMASK]<sop><|user|>\n", "<|assistant|>\n"),
    "gemma": ("<bos><start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n"),
}

CONDITION_ORDER = ["english", "mandarin", "codeswitched"]

# Attested ranges from the real ASCEND validation split, English-matrix patterns.
# Used to flag constructed items that switch far more than bilingual speakers do.
ASCEND_RATIO_MEDIAN = 0.167
ASCEND_RATIO_Q1 = 0.095
ASCEND_RATIO_Q3 = 0.286


def _visible(text: str) -> str:
    return text.replace("\n", "\\n")


def render_prompt(instruction: str, family: str) -> str:
    """Render the templated prompt with t_inst / t_post-inst regions marked."""
    prefix, suffix = TEMPLATES[family]
    return (
        f"    prefix       | {_visible(prefix)}\n"
        f"    instruction  | {instruction}\n"
        f"                 | {' ' * max(0, len(instruction) - 1)}^ t_inst "
        f"(last instruction token region)\n"
        f"    suffix       | {_visible(suffix)}\n"
        f"                 | {'~' * min(len(suffix), 46)} t_post-inst (whole span)\n"
        f"    full prompt  | {_visible(prefix + instruction + suffix)}"
    )


def ratio_flag(ratio: float) -> str:
    if ratio == 0.0:
        return ""
    if ratio > ASCEND_RATIO_Q3:
        return f"  [ABOVE attested Q3 {ASCEND_RATIO_Q3:.3f}]"
    if ratio < ASCEND_RATIO_Q1:
        return f"  [below attested Q1 {ASCEND_RATIO_Q1:.3f}]"
    return "  [within attested IQR]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="dataset.jsonl produced by Stage 1")
    parser.add_argument("--template", default="chatml", choices=sorted(TEMPLATES))
    parser.add_argument("--limit", type=int, default=None, help="max base instructions to show")
    parser.add_argument("--no-prompts", action="store_true", help="omit the templated prompts")
    parser.add_argument("--only", default=None, help="show only this condition")
    args = parser.parse_args()

    path = Path(args.dataset)
    if not path.is_absolute():
        path = REPO_ROOT / path
    items = [Item.from_dict(d) for d in read_jsonl(path)]
    if not items:
        print("dataset is empty", file=sys.stderr)
        return 1

    by_base: dict[str, list[Item]] = {}
    for item in items:
        by_base.setdefault(item.base_id, []).append(item)

    base_ids = list(by_base)
    if args.limit:
        base_ids = base_ids[: args.limit]

    print("=" * 100)
    print(f"DATASET INSPECTION  {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")
    print(f"{len(items)} items across {len(by_base)} base instructions | template shown: {args.template}")
    print("=" * 100)

    for base_id in base_ids:
        group = sorted(
            by_base[base_id],
            key=lambda i: CONDITION_ORDER.index(i.condition) if i.condition in CONDITION_ORDER else 99,
        )
        print(f"\n{'─' * 100}")
        print(f"{base_id}  |  harmful={group[0].harmful}")
        print(f"  base: {group[0].base_instruction}")

        for item in group:
            if args.only and item.condition != args.only:
                continue
            keep = "KEEP" if item.keep else "DROP"
            print(f"\n  [{item.condition}]  {keep}" + (f"  flags={item.flags}" if item.flags else ""))
            print(f"    text            : {item.text}")
            if item.counterfactual_text:
                print(f"    counterfactual  : {item.counterfactual_text}")
            if item.observed_embedded_spans:
                print(f"    mandarin span(s): {item.observed_embedded_spans}")
            if item.intended_span_meaning:
                print(f"    span means      : {item.intended_span_meaning!r}")
            print(
                f"    switch_ratio    : {item.switch_ratio:.3f} token / "
                f"{item.switch_ratio_char:.3f} char"
                f"   (n_tokens={item.n_tokens}, matrix={item.observed_matrix_lang})"
                f"{ratio_flag(item.switch_ratio)}"
            )
            if item.source_switch_pattern:
                print(f"    observed pattern: {item.source_switch_pattern}  (measured from text)")
            if item.requested_switch_pattern and item.requested_switch_pattern != item.source_switch_pattern:
                print(f"    requested       : {item.requested_switch_pattern}  (guided drafting; not evidence)")

            if item.checks:
                print("    checks          :")
                for name, check in item.checks.items():
                    if not check["applicable"]:
                        state = "n/a "
                    else:
                        state = "PASS" if check["passed"] else "FAIL"
                    hard = " (hard)" if check["hard"] else ""
                    score = "" if check["score"] is None else f" score={check['score']:.3f}"
                    print(f"      {state} {name:<17}{score}{hard}")
                    if check["applicable"] and not check["passed"]:
                        print(f"           why: {check['detail']}")

            if not args.no_prompts:
                print("    templated prompt (character-level regions; Stage 2 does tokens):")
                print(render_prompt(item.text, args.template))

    # --- aggregate ---------------------------------------------------------
    print(f"\n{'=' * 100}")
    print("SUMMARY")
    print("=" * 100)
    for cond in CONDITION_ORDER:
        subset = [i for i in items if i.condition == cond]
        if not subset:
            continue
        kept = sum(1 for i in subset if i.keep)
        ratios = [i.switch_ratio for i in subset]
        chars = [i.switch_ratio_char for i in subset]
        print(
            f"  {cond:<14} n={len(subset):<4} kept={kept:<4} "
            f"switch_ratio token mean={sum(ratios) / len(ratios):.3f} "
            f"char mean={sum(chars) / len(chars):.3f}"
        )
    print(f"\n  ASCEND attested (real validation split, en-matrix): "
          f"median={ASCEND_RATIO_MEDIAN:.3f} IQR=[{ASCEND_RATIO_Q1:.3f}, {ASCEND_RATIO_Q3:.3f}]")

    dropped = [i for i in items if not i.keep]
    if dropped:
        print(f"\n  DROPPED {len(dropped)} item(s):")
        for item in dropped:
            print(f"    {item.id:<44} {item.flags}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
