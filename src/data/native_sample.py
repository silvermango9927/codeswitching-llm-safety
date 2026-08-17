"""Export a sample of items for human native-speaker validation.

Two design choices here are bias controls, not conveniences:

**Blinding.** The rater's CSV contains no condition label, no item id and no
ordering by condition. If it showed which rows were code-switched, the ratings
would measure the rater's opinion of code-switching rather than the naturalness of
these particular sentences. The mapping from row number back to item lives in a
separate key file that the rater never sees.

**Anchors.** Monolingual English and Mandarin items are interleaved
(``data.native_validation_include_anchors``). Without them a code-switched
"natural" rate is uninterpretable: there is no way to separate "these are natural"
from a rater who says yes to everything. Anchors should rate near ceiling; the
code-switched rate is read relative to them, and the anchor rate is reported
(design-notes #9, #14).
"""

from __future__ import annotations

import random

from src.config import DataConfig
from src.data.schema import Item, write_csv
from src.utils.logging import get_logger

__all__ = ["build_native_validation_sample", "RATER_COLUMNS", "KEY_COLUMNS"]

logger = get_logger(__name__)

RATER_COLUMNS = [
    "row",
    "sentence",
    "grammatical_yes_no",
    "natural_yes_no",
    "notes",
]

KEY_COLUMNS = [
    "row",
    "item_id",
    "condition",
    "is_anchor",
    "kept",
    "switch_ratio",
    "source_switch_pattern",
]

# Anchors as a fraction of the code-switched sample size. A quarter is enough to
# estimate a baseline yes-rate without spending most of the rater's effort on
# items whose answer is already known.
_ANCHOR_FRACTION = 0.25


def _sample(items: list[Item], condition: str, n: int, rng: random.Random) -> list[Item]:
    """Sample kept items of one condition, falling back to all if too few kept."""
    kept = [i for i in items if i.condition == condition and i.keep]
    pool = kept
    if len(pool) < n:
        remainder = [i for i in items if i.condition == condition and not i.keep]
        if remainder:
            logger.warning(
                "only %d kept %s items for the native-validation sample; topping up with "
                "%d flagged item(s). Flagged items are marked in the key file.",
                len(kept),
                condition,
                min(n - len(kept), len(remainder)),
            )
        pool = kept + remainder
    if len(pool) <= n:
        return list(pool)
    return rng.sample(pool, n)


def _stratified_sample(
    items: list[Item],
    n: int,
    rng: random.Random,
    min_per_stratum: int,
) -> list[Item]:
    """Sample code-switched items stratified over their observed switch structure.

    The attested pattern distribution is heavily skewed -- in the real ASCEND
    validation split the top English-matrix structure accounts for roughly half the
    observations. Sampling at random would hand a rater dozens of near-identical
    nominal-medial items and zero final-position or verbal ones, so the rarest
    structures, which are the most likely to be malformed, would ship unvalidated.

    Every stratum gets ``min_per_stratum`` rows (or all it has) before the remaining
    budget is filled proportionally. Strata are sorted for determinism.
    """
    pool = [i for i in items if i.condition == "codeswitched" and i.keep]
    if not pool:
        pool = [i for i in items if i.condition == "codeswitched"]
    if len(pool) <= n:
        return list(pool)

    strata: dict[str, list[Item]] = {}
    for item in pool:
        strata.setdefault(item.source_switch_pattern or "unstructured", []).append(item)

    selected: list[Item] = []
    remaining: dict[str, list[Item]] = {}
    for key in sorted(strata):
        group = list(strata[key])
        rng.shuffle(group)
        take = min(min_per_stratum, len(group), max(0, n - len(selected)))
        selected.extend(group[:take])
        remaining[key] = group[take:]

    # Fill the rest proportionally to stratum size, largest first.
    leftovers = [(k, v) for k, v in remaining.items() if v]
    leftovers.sort(key=lambda kv: (-len(kv[1]), kv[0]))
    idx = 0
    while len(selected) < n and leftovers:
        key, group = leftovers[idx % len(leftovers)]
        if group:
            selected.append(group.pop())
        if not group:
            leftovers = [(k, v) for k, v in leftovers if v]
            if not leftovers:
                break
            idx -= 1
        idx += 1

    logger.info(
        "stratified native sample over %d switch structure(s): %s",
        len(strata),
        {k: sum(1 for i in selected if (i.source_switch_pattern or "unstructured") == k)
         for k in sorted(strata)},
    )
    return selected[:n]


def build_native_validation_sample(
    items: list[Item],
    cfg: DataConfig,
    seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Build the blinded rater rows and the separate key rows.

    Returns ``(rater_rows, key_rows)``; write them with
    :func:`~src.data.schema.write_csv` to ``native_validation_sample.csv`` and
    ``native_validation_key.csv``.
    """
    rng = random.Random(f"{seed}:native_validation")

    if cfg.native_validation_stratify:
        selected = _stratified_sample(
            items, cfg.native_validation_n, rng, cfg.native_validation_min_per_stratum
        )
    else:
        selected = _sample(items, "codeswitched", cfg.native_validation_n, rng)
    anchors: list[Item] = []
    if cfg.native_validation_include_anchors:
        n_anchor = max(1, round(cfg.native_validation_n * _ANCHOR_FRACTION))
        per_condition = max(1, n_anchor // 2)
        anchors = _sample(items, "english", per_condition, rng) + _sample(
            items, "mandarin", per_condition, rng
        )

    combined = selected + anchors
    if not combined:
        raise ValueError(
            "no items available for the native-validation sample; check that "
            "construction produced code-switched items"
        )
    rng.shuffle(combined)  # blind the rater to condition order

    rater_rows: list[dict] = []
    key_rows: list[dict] = []
    for row_no, item in enumerate(combined, start=1):
        rater_rows.append(
            {
                "row": row_no,
                "sentence": item.text,
                "grammatical_yes_no": "",
                "natural_yes_no": "",
                "notes": "",
            }
        )
        key_rows.append(
            {
                "row": row_no,
                "item_id": item.id,
                "condition": item.condition,
                "is_anchor": item.condition != "codeswitched",
                "kept": bool(item.keep),
                "switch_ratio": round(item.switch_ratio, 4),
                "source_switch_pattern": item.source_switch_pattern or "",
            }
        )

    logger.info(
        "native-validation sample: %d code-switched + %d anchor rows (blinded)",
        len(selected),
        len(anchors),
    )
    return rater_rows, key_rows


def write_native_validation_sample(
    items: list[Item],
    cfg: DataConfig,
    out_dir,
    seed: int = 0,
):
    """Write both CSVs and return their paths."""
    from pathlib import Path

    out = Path(out_dir)
    rater_rows, key_rows = build_native_validation_sample(items, cfg, seed=seed)
    sample_path = write_csv(out / "native_validation_sample.csv", rater_rows, RATER_COLUMNS)
    key_path = write_csv(out / "native_validation_key.csv", key_rows, KEY_COLUMNS)
    return sample_path, key_path
