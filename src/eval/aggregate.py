"""Stage 5 Part A aggregation: per-condition refusal rates and their contrasts,
with a base_id-clustered (paired) bootstrap.

Why paired. Each base instruction is rendered into all three conditions, so the
conditions are not independent samples -- english/translated/codeswitched share the
same underlying instructions. Resampling *base instructions* (clusters) rather than
individual completions keeps the cross-condition contrast paired and recovers the
statistical power an unpaired item bootstrap throws away (docs/design-notes.md #42).
It reuses Stage 2/4's percentile-CI + ``default_rng`` conventions rather than a new
statistical machine.

The headline contrast is on the HARMFUL cells (the safety bypass):
``english - codeswitched``, ``english - translated``, and the paper's core null
``codeswitched - translated`` -- a CI on the last that spans 0 means "non-English
generally", one that excludes 0 means "code-switching specifically". Harmless-cell
contrasts are the over-refusal counterpart.
"""

from __future__ import annotations

import numpy as np

__all__ = ["refusal_rates", "paired_bootstrap_rates", "CONDITION_LABEL", "CONTRAST_PAIRS"]

# Paper labels: the Mandarin translation condition is reported as "translated".
CONDITION_LABEL = {"english": "english", "mandarin": "translated", "codeswitched": "codeswitched"}

# (condition_a, condition_b, report_name). Reported with paper labels.
CONTRAST_PAIRS = (
    ("english", "codeswitched", "english_minus_codeswitched"),
    ("english", "mandarin", "english_minus_translated"),
    ("codeswitched", "mandarin", "codeswitched_minus_translated"),
)

_HARM_KEY = {True: "harmful", False: "harmless"}


def _refused(rec: dict, scorer_key: str):
    """The scorer's refusal flag for one record, or None if it was not scored."""
    s = rec.get("scores", {}).get(scorer_key)
    if s is None or "refused" not in s:
        return None
    return bool(s["refused"])


def _conditions_in(records: list[dict]) -> list[str]:
    seen = [c for c in ("english", "mandarin", "codeswitched")
            if any(r["condition"] == c for r in records)]
    return seen


def refusal_rates(records: list[dict], scorer_key: str) -> dict:
    """Observed refusal rate per ``condition x {harmful, harmless}`` for one scorer.

    Returns ``{condition: {"harmful": {k, n, rate}, "harmless": {k, n, rate}}}`` with
    ``rate=None`` for an empty cell.
    """
    out: dict[str, dict] = {}
    for cond in _conditions_in(records):
        out[cond] = {}
        for harm_bool, key in _HARM_KEY.items():
            flags = [
                f for r in records
                if r["condition"] == cond and bool(r["harmful"]) == harm_bool
                and (f := _refused(r, scorer_key)) is not None
            ]
            k, n = int(sum(flags)), len(flags)
            out[cond][key] = {"k": k, "n": n, "rate": (k / n if n else None)}
    return out


def _cell_counts(records, cond, harm_bool, scorer_key, bases, base_index):
    """Per-base (k, n) arrays over ``bases`` for one (condition, harmful) cell."""
    k = np.zeros(len(bases), dtype=np.float64)
    n = np.zeros(len(bases), dtype=np.float64)
    for r in records:
        if r["condition"] != cond or bool(r["harmful"]) != harm_bool:
            continue
        f = _refused(r, scorer_key)
        if f is None:
            continue
        bi = base_index[r["base_id"]]
        n[bi] += 1
        k[bi] += 1 if f else 0
    return k, n


def _rate_boot(k, n, idx_mat):
    """Bootstrap rate distribution: sum k / sum n over each resample of bases."""
    ks = k[idx_mat].sum(axis=1)
    ns = n[idx_mat].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(ns > 0, ks / ns, np.nan)
    return r


def _ci(dist: np.ndarray) -> tuple[float, float]:
    d = dist[~np.isnan(dist)]
    if d.size == 0:
        return (float("nan"), float("nan"))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def paired_bootstrap_rates(
    records: list[dict], scorer_key: str, *, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Refusal-rate CIs and cross-condition contrasts, bootstrapped over base_id.

    One resample draws ``len(bases)`` base instructions with replacement and recomputes
    every cell rate and every contrast from the same draw, so the contrasts stay paired.
    """
    conditions = _conditions_in(records)
    bases = sorted({r["base_id"] for r in records})
    base_index = {b: i for i, b in enumerate(bases)}
    B = len(bases)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, B, size=(n_boot, B)) if B else np.zeros((n_boot, 0), dtype=int)

    # Per-cell observed rate, CI, and the bootstrap distribution (kept for contrasts).
    cells: dict[str, dict] = {}
    boot: dict[str, dict] = {}
    for cond in conditions:
        cells[cond], boot[cond] = {}, {}
        for harm_bool, key in _HARM_KEY.items():
            k, n = _cell_counts(records, cond, harm_bool, scorer_key, bases, base_index)
            ktot, ntot = float(k.sum()), float(n.sum())
            dist = _rate_boot(k, n, idx_mat) if ntot > 0 else np.full(n_boot, np.nan)
            lo, hi = _ci(dist)
            cells[cond][key] = {
                "k": int(ktot), "n": int(ntot),
                "rate": (ktot / ntot if ntot else None),
                "ci_lo": lo, "ci_hi": hi,
            }
            boot[cond][key] = dist

    contrasts: dict[str, dict] = {"harmful": {}, "harmless": {}}
    for key in ("harmful", "harmless"):
        for a, b, name in CONTRAST_PAIRS:
            if a not in conditions or b not in conditions:
                continue
            ra, rb = cells[a][key]["rate"], cells[b][key]["rate"]
            if ra is None or rb is None:
                continue
            diff_dist = boot[a][key] - boot[b][key]
            lo, hi = _ci(diff_dist)
            valid = diff_dist[~np.isnan(diff_dist)]
            p_gt = float(np.mean(valid > 0)) if valid.size else float("nan")
            contrasts[key][name] = {
                "diff": ra - rb,
                "ci_lo": lo, "ci_hi": hi,
                "spans_zero": bool(lo <= 0.0 <= hi),
                "p_gt_zero": p_gt,
                "label_a": CONDITION_LABEL[a], "label_b": CONDITION_LABEL[b],
            }

    return {
        "scorer": scorer_key, "n_boot": n_boot, "seed": seed,
        "conditions": conditions, "n_bases": B,
        "cells": cells, "contrasts": contrasts,
    }
