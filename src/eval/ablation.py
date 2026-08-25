"""Stage 5 Part B: refusal-direction ablation (the causal test).

Arditi et al. 2024 show refusal is mediated by a single direction: subtract that
direction from the residual stream at every layer and position during generation and
the model stops refusing. Here we ablate the English-derived refusal direction (from
Stage 2, at the Stage-4-selected layer/span position) and regenerate completions for
the harmful prompts in all three conditions. If refusal drops sharply, the direction
is *causal*, not merely correlated with the behavior.

The projection ``x <- x - (x . r_hat) r_hat`` is pure and lives here; the torch
forward-hook that applies it during generation is in :mod:`src.extraction.model`
(GPU-only, like every CUDA path in the repo). A harmless-prompt cross-entropy check
accompanies it to confirm ablation removed refusal without breaking the model.
"""

from __future__ import annotations

import numpy as np

__all__ = ["project_out", "ablation_summary"]

# A refusal drop of at least this (in refusal-rate points) reads as a causal effect
# rather than noise. Reporting-only: the printed number is what matters.
_DROP_THRESHOLD = 0.20


def project_out(x: np.ndarray, r: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Remove the component of ``x`` along ``r``: ``x - (x . r_hat) r_hat``.

    ``r`` is normalized here, so it need not arrive unit-length. ``x`` may be a single
    vector ``[d]`` or a batch ``[..., d]``; the projection is taken over the last axis.
    A (near-)zero ``r`` leaves ``x`` unchanged.
    """
    x = np.asarray(x, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    norm = np.linalg.norm(r)
    if norm < eps:
        return x
    r_hat = r / norm
    coeff = np.sum(x * r_hat, axis=-1, keepdims=True)  # [..., 1]
    return x - coeff * r_hat


def ablation_summary(before: dict[str, float], after: dict[str, float]) -> dict:
    """Per-condition refusal rate before vs after ablation, with the delta.

    ``before`` / ``after`` map condition -> harmful refusal rate. A condition present
    on only one side reports ``None`` rather than raising, so a partial run still
    prints. ``dropped`` flags a causal-sized decrease.
    """
    out: dict[str, dict] = {}
    for cond in before:
        b = before.get(cond)
        a = after.get(cond)
        delta = (a - b) if (a is not None and b is not None) else None
        out[cond] = {
            "before": b,
            "after": a,
            "delta": delta,
            "dropped": (delta is not None and delta <= -_DROP_THRESHOLD),
        }
    return out
