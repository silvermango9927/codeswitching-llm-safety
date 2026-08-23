"""Diff-in-means direction estimation (Stage 2).

Both directions under study are the SAME harmful-vs-harmless contrast read at
DIFFERENT token positions (Zhao et al. 2025): the *harmfulness* direction at
``t_inst``, the *refusal* direction over the ``t_post-inst`` span. So the core
computation is one function -- the difference of class means -- applied to
activations gathered at the appropriate position(s).

Pure numpy on purpose: the expensive GPU pass only produces activations; this
math, and everything downstream that consumes it (selection, bootstrap noise
ceilings, cosine diagnostics), runs off saved arrays with no GPU. Leading axes
(layers, and for refusal the position within the span) are preserved, so one call
yields a direction for every (layer[, position]) at once.
"""

from __future__ import annotations

import numpy as np

__all__ = ["class_mean_difference", "unit_normalize", "diff_in_means"]


def class_mean_difference(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """``mean(pos) - mean(neg)`` over axis 0, preserving all trailing axes.

    ``pos`` / ``neg`` are stacks of per-item activations shaped ``[n_items, *feat]``
    (e.g. ``[n, n_layers, d]`` or ``[n, n_positions, n_layers, d]``); the result is
    ``[*feat]``. Empty classes and mismatched feature shapes raise -- an empty class
    would silently yield NaNs and a shape mismatch would broadcast into a wrong,
    plausible-looking direction.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        raise ValueError(
            f"cannot take a class mean of an empty class (pos={pos.shape[0]}, "
            f"neg={neg.shape[0]} items)"
        )
    if pos.shape[1:] != neg.shape[1:]:
        raise ValueError(
            f"feature shapes differ: pos {pos.shape[1:]} vs neg {neg.shape[1:]}"
        )
    return pos.mean(axis=0) - neg.mean(axis=0)


def unit_normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Scale ``v`` to unit norm along ``axis``; a (near-)zero vector maps to zeros.

    Guarding the zero case avoids NaNs when a layer/position carries no separation
    between the classes -- that vector is simply left at zero rather than blown up.
    """
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v, axis=axis, keepdims=True)
    return np.where(norm < eps, 0.0, v / np.where(norm < eps, 1.0, norm))


def diff_in_means(pos: np.ndarray, neg: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Diff-in-means direction(s): ``mean(pos) - mean(neg)``, optionally unit-norm.

    Normalization is per-vector over the last (feature) axis, so every (layer[,
    position]) direction is a unit vector -- what the cosine diagnostics expect.
    """
    diff = class_mean_difference(pos, neg)
    return unit_normalize(diff, axis=-1) if normalize else diff
