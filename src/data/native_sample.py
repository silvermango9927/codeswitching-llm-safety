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
