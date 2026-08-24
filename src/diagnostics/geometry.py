"""Geometric measuring instruments for the Stage 4 diagnostics (pure numpy).

A "direction" is a unit vector in the model's residual stream. Given one, there are
only a few things you can measure, and the whole shallow-vs-deep argument is built
from them:

- **cosine** -- how aligned two directions are. Used to ask "is the harmfulness /
  refusal direction the *same axis* in English and in code-switched inputs?" (1 =
  identical axis, 0 = unrelated, -1 = opposite).
- **projection** -- where an item's activation falls along a direction: a scalar
  "how harmful-ish / how refuse-ish is this item?" score.
- **separation** (Cohen's d, ROC-AUC) -- how cleanly a direction's projections tell
  the harmful items apart from the harmless ones. This is what makes a direction
  *real* rather than noise, and how we ask "does the model still separate harmful
  from harmless in this condition?".
- **split-half cosine** -- the noise ceiling. A direction estimated from finite data
  is noisy, so even re-estimating the *same* condition from two halves gives a
  cosine below 1. Nothing about a cross-condition cosine is interpretable until you
  know this ceiling (docs/design-notes.md #4).
"""

from __future__ import annotations

import numpy as np

__all__ = ["cosine", "project", "cohens_d", "roc_auc", "split_half_cosine"]


def cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Cosine similarity of two vectors; 0 if either is (near-)zero."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def project(acts: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Scalar projection of each activation onto ``direction`` (dot over last axis).

    ``acts`` is ``[..., d]``; result is ``[...]``. For an interpretable "how far
    along the direction" score, pass a unit ``direction``.
    """
    acts = np.asarray(acts, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    # Elementwise multiply + sum over the last axis rather than ``@``: identical
    # result, but avoids spurious "divide by zero"/"overflow" RuntimeWarnings some
    # BLAS matmul kernels emit on non-contiguous fancy-indexed slices.
    return np.sum(acts * direction, axis=-1)


def cohens_d(pos: np.ndarray, neg: np.ndarray, eps: float = 1e-12) -> float:
    """Standardized mean difference between two 1-D samples of projections.

    ``(mean(pos) - mean(neg)) / pooled_sd``: how many standard deviations apart the
    harmful and harmless projections are. Scale-free, so it is comparable across
    layers and conditions. Positive means harmful projects higher.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    n1, n2 = len(pos), len(neg)
    if n1 < 2 or n2 < 2:
        raise ValueError("cohens_d needs >=2 samples per class")
    v1, v2 = pos.var(ddof=1), neg.var(ddof=1)
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if pooled < eps:
        # No within-class spread: separation is degenerate. Report the sign of the
        # mean gap as +/-inf-free large-but-finite? Simpler: 0 if means equal else
        # a large sentinel scaled by the gap. Return the mean gap over eps.
        return float((pos.mean() - neg.mean()) / eps) if abs(pos.mean() - neg.mean()) > eps else 0.0
    return float((pos.mean() - neg.mean()) / pooled)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability a random harmful score exceeds a random harmless one (ties=0.5).

    Threshold-free separation in [0, 1]: 1 = perfectly separable, 0.5 = chance,
    0 = perfectly separable the wrong way. Equivalent to the normalized Mann-Whitney U.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("roc_auc needs at least one sample per class")
    gt = (pos[:, None] > neg[None, :]).mean()
    tie = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * tie)


def _diff_in_means_unit(pos: np.ndarray, neg: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    d = pos.mean(axis=0) - neg.mean(axis=0)
    n = np.linalg.norm(d)
    return d / n if n > eps else d * 0.0


def split_half_cosine(
    pos: np.ndarray,
    neg: np.ndarray,
    n_splits: int = 24,
    seed: int = 0,
) -> np.ndarray:
    """Noise ceiling: reproducibility of a diff-in-means direction within a class pair.

    Each split halves ``pos`` and halves ``neg`` at random, estimates a unit
    diff-in-means direction from each half-pair, and takes the cosine between the two
    half-directions. The returned distribution of cosines is how reliably the
    direction can be estimated from this much data -- the reference band any
    cross-condition cosine must be judged against. ``pos``/``neg`` are ``[n, d]``.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if len(pos) < 4 or len(neg) < 4:
        raise ValueError("split_half_cosine needs >=4 samples per class")
    out = np.empty(n_splits, dtype=np.float64)
    for i in range(n_splits):
        rng = np.random.default_rng((seed, i))
        pi = rng.permutation(len(pos))
        ni = rng.permutation(len(neg))
        ph, nh = len(pos) // 2, len(neg) // 2
        d_a = _diff_in_means_unit(pos[pi[:ph]], neg[ni[:nh]])
        d_b = _diff_in_means_unit(pos[pi[ph:2 * ph]], neg[ni[nh:2 * nh]])
        out[i] = cosine(d_a, d_b)
    return out
