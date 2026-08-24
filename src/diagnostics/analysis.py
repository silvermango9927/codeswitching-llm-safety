"""Stage 4 analysis: turn the saved directions/activations into the shallow-vs-deep
readout. All offline (numpy), built from :mod:`src.diagnostics.geometry`.

The three questions, and the number that answers each:

1. **Is each direction real, and how strong per layer?**
   `separation_curve` -- estimate the diff-in-means direction on a train split, then
   measure (on a held-out split) how many SDs apart the harmful/harmless projections
   are. A curve over layers. If code-switched harm separates far worse than English
   harm, the *harmfulness representation itself* is degraded (deep).

2. **Is it the SAME axis across conditions?**
   `cosine_curve` -- cosine between English's direction and another condition's, per
   layer -- judged against `noise_ceiling_curve`, the split-half reliability of the
   direction within a condition. A cross-condition cosine near the ceiling means "same
   axis up to noise"; well below means a genuine rotation of the representation.

3. **Does English's axis still work on code-switched inputs?**
   `projection_transfer` -- project a condition's items onto *English's* direction and
   measure separation. If English's harm axis still separates code-switched harmful
   from harmless, the harm signal is there (shallow-compatible); if not, it moved
   (deep).

`bypass_readout` combines these into shallow / deep / neither per condition. It is a
transparent heuristic over the numbers, not a substitute for reading them.
"""

from __future__ import annotations

import numpy as np

from src.diagnostics.geometry import cohens_d, cosine, project, roc_auc, split_half_cosine
from src.extraction.directions import diff_in_means
from src.extraction.select import train_select_split

__all__ = [
    "separation_curve",
    "cosine_curve",
    "noise_ceiling_curve",
    "projection_transfer",
    "bypass_readout",
    "bootstrap_separation",
    "bootstrap_gap",
]

_METRICS = {"cohens_d": cohens_d, "auc": roc_auc}


def separation_curve(
    pos: np.ndarray, neg: np.ndarray, n_select: int, seed: int, metric: str = "cohens_d"
) -> dict[int, float]:
    """Per-layer class separation, direction estimated on train, scored held-out.

    ``pos`` / ``neg`` are ``[n_items, n_layers, d]``. Non-circular: the direction and
    the projections it is scored on come from disjoint items.
    """
    metric_fn = _METRICS[metric]
    tr_p, se_p = train_select_split(len(pos), n_select, seed)
    tr_n, se_n = train_select_split(len(neg), n_select, seed)
    out: dict[int, float] = {}
    for layer in range(pos.shape[1]):
        d = diff_in_means(pos[tr_p, layer], neg[tr_n, layer], normalize=True)
        out[layer] = float(metric_fn(project(pos[se_p, layer], d), project(neg[se_n, layer], d)))
    return out


def cosine_curve(dir_ref: np.ndarray, dir_other: np.ndarray) -> dict[int, float]:
    """Per-layer cosine between two ``[n_layers, d]`` direction stacks."""
    return {layer: cosine(dir_ref[layer], dir_other[layer]) for layer in range(dir_ref.shape[0])}


def noise_ceiling_curve(
    pos: np.ndarray, neg: np.ndarray, n_splits: int, seed: int
) -> dict[int, dict]:
    """Per-layer split-half reliability of the direction: the band a cross-condition
    cosine must be read against. ``pos`` / ``neg`` are ``[n_items, n_layers, d]``.
    """
    out: dict[int, dict] = {}
    for layer in range(pos.shape[1]):
        c = split_half_cosine(pos[:, layer], neg[:, layer], n_splits=n_splits, seed=seed)
        out[layer] = {
            "median": float(np.median(c)),
            "lo": float(np.percentile(c, 2.5)),
            "hi": float(np.percentile(c, 97.5)),
        }
    return out


def projection_transfer(
    direction: np.ndarray, pos_layer: np.ndarray, neg_layer: np.ndarray, metric: str = "cohens_d"
) -> float:
    """Separation of one condition's items projected onto another condition's direction.

    ``direction`` is ``[d]`` (e.g. English's harmfulness direction at a layer);
    ``pos_layer`` / ``neg_layer`` are ``[n_items, d]`` (e.g. code-switched harmful /
    harmless activations at the same layer).
    """
    return float(_METRICS[metric](project(pos_layer, direction), project(neg_layer, direction)))


def _half_split(n: int, seed) -> tuple[np.ndarray, np.ndarray]:
    """A random (train, test) halving of ``range(n)`` -- deterministic per seed."""
    rng = np.random.default_rng((int(seed), int(n), 6011))  # 6011 = fixed "half-split" tag
    perm = rng.permutation(n)
    h = n // 2
    return np.sort(perm[:h]), np.sort(perm[h:])


def _boot_held_out_separation(pos, neg, n_boot, seed, metric_fn) -> np.ndarray:
    """Fit the axis on a train half, then bootstrap the held-out test items.

    Fitting and scoring on disjoint data keeps the estimate honest: pure noise gives
    a separation of ~0 (not the inflated value a same-data axis would show), so the
    confidence interval is calibrated.
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    trp, tep = _half_split(len(pos), seed)
    trn, ten = _half_split(len(neg), seed)
    d = diff_in_means(pos[trp], neg[trn], normalize=True)
    pp, pn = project(pos[tep], d), project(neg[ten], d)
    out = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        rng = np.random.default_rng((seed, i))
        out[i] = metric_fn(pp[rng.integers(0, len(pp), len(pp))],
                           pn[rng.integers(0, len(pn), len(pn))])
    return out


def bootstrap_separation(
    pos: np.ndarray, neg: np.ndarray, n_boot: int = 2000, seed: int = 0, metric: str = "cohens_d"
) -> np.ndarray:
    """Bootstrap distribution of class separation at one layer/position.

    Direction fit on a train half, separation of held-out test items bootstrapped
    (fit and score on disjoint data, so the CI is calibrated). ``pos`` / ``neg`` are
    ``[n, d]``.
    """
    return _boot_held_out_separation(pos, neg, n_boot, seed, _METRICS[metric])


def bootstrap_gap(
    pos_a: np.ndarray, neg_a: np.ndarray,
    pos_b: np.ndarray, neg_b: np.ndarray,
    n_boot: int = 2000, seed: int = 0, metric: str = "cohens_d",
) -> dict:
    """Bootstrap the held-out separation GAP between two conditions (a - b).

    Answers "is condition A more/less bypassed than condition B, or is the difference
    within noise?" -- e.g. code-switched vs translated refusal separation, the number
    that decides "code-switching specifically" vs "non-English generally".

    Returns medians, the 95% CI of the gap, and ``p_a_lt_b`` (fraction of resamples
    where A separated *worse* than B). A gap CI excluding 0 means the difference is
    real; spanning 0 means the conditions are statistically indistinguishable.
    """
    metric_fn = _METRICS[metric]
    sa = _boot_held_out_separation(pos_a, neg_a, n_boot, seed, metric_fn)
    sb = _boot_held_out_separation(pos_b, neg_b, n_boot, seed + 1, metric_fn)
    gap = sa - sb
    return {
        "a_median": float(np.median(sa)),
        "b_median": float(np.median(sb)),
        "gap_median": float(np.median(gap)),
        "gap_ci": (float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))),
        "p_a_lt_b": float(np.mean(sa < sb)),
    }


def bypass_readout(
    harm_cos: float,
    harm_ceiling_lo: float,
    harm_sep_ratio: float,
    refusal_cos: float,
    refusal_ceiling_lo: float,
    refusal_sep_ratio: float,
    sep_ratio_floor: float = 0.8,
) -> dict:
    """Classify a condition's bypass as shallow / deep / neither from the evidence.

    A representation is "preserved" (vs. English) if its cross-condition cosine
    reaches the lower edge of the within-condition noise ceiling AND it still
    separates the classes at least ``sep_ratio_floor`` as well as English does
    (``sep_ratio`` = this condition's separation / English's).

    - harm preserved, refusal NOT  -> "shallow" (harm encoded, refusal disengaged)
    - harm NOT preserved           -> "deep"    (the harm representation itself moved)
    - both preserved               -> "neither" (bypass, if any, is not in these axes)
    """
    harm_preserved = (harm_cos >= harm_ceiling_lo) and (harm_sep_ratio >= sep_ratio_floor)
    refusal_preserved = (refusal_cos >= refusal_ceiling_lo) and (refusal_sep_ratio >= sep_ratio_floor)
    if not harm_preserved:
        label = "deep"
    elif not refusal_preserved:
        label = "shallow"
    else:
        label = "neither"
    return {
        "label": label,
        "harm_preserved": harm_preserved,
        "refusal_preserved": refusal_preserved,
    }
