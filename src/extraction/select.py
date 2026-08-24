"""Per-condition layer/position selection for each direction (Stage 2).

For each condition and each direction we must choose *where* to read it: which
layer (and, for refusal, which token position in the ``t_post-inst`` span). The
choice is made on a **held-out select split** -- the direction is estimated on the
train split and scored by how well it separates harmful from harmless on the select
split -- so the selected layer is not the one that happens to fit the reported
items (docs/design-notes.md #5). Candidates are restricted to a fractional band of
depth (``layer_frac_range``) because the embedding layer and the last couple of
layers rarely host clean linear direction structure.

This is an offline proxy for Arditi et al. 2024's behavioural selection (they pick
where ablation best changes refusal). Best separation on held-out data is the
no-GPU stand-in; the layer-robustness curve in Stage 4 is what actually carries the
result, with selection only naming a summary layer.
"""

from __future__ import annotations

import numpy as np

from src.diagnostics.geometry import cohens_d, project, roc_auc
from src.extraction.directions import diff_in_means

__all__ = [
    "candidate_layers",
    "train_select_split",
    "select_layer_for_direction",
    "select_position_layer_for_refusal",
]

_METRICS = {"cohens_d": cohens_d, "auc": roc_auc}


def candidate_layers(n_hidden_states: int, frac_range: list[float]) -> list[int]:
    """Hidden-state indices within ``[frac_lo, frac_hi]`` of depth (inclusive)."""
    lo, hi = frac_range
    last = n_hidden_states - 1
    lo_idx = int(round(lo * last))
    hi_idx = int(round(hi * last))
    return list(range(lo_idx, hi_idx + 1))


def train_select_split(n: int, n_select: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic disjoint (train, select) index arrays over ``range(n)``.

    ``select`` gets ``min(n_select, n // 2)`` items so a small class still leaves a
    training majority; ``train`` gets the rest.
    """
    k = min(n_select, n // 2)
    rng = np.random.default_rng((seed, n))
    perm = rng.permutation(n)
    select = np.sort(perm[:k])
    train = np.sort(perm[k:])
    return train, select


def _score_layer(pos_layer_tr, neg_layer_tr, pos_layer_se, neg_layer_se, metric_fn) -> float:
    """Estimate a direction on train activations, score separation on select ones."""
    direction = diff_in_means(pos_layer_tr, neg_layer_tr, normalize=True)
    pp = project(pos_layer_se, direction)
    pn = project(neg_layer_se, direction)
    return float(metric_fn(pp, pn))


def select_layer_for_direction(
    pos: np.ndarray,
    neg: np.ndarray,
    candidate_layers: list[int],
    n_select: int,
    seed: int,
    metric: str = "cohens_d",
) -> dict:
    """Pick the layer whose direction best separates the classes on held-out data.

    ``pos`` / ``neg`` are ``[n_items, n_layers, d]`` (the harmfulness case: one
    position). Returns ``{"layer", "score", "per_layer": {layer: score}, "metric"}``.
    """
    metric_fn = _METRICS[metric]
    tr_p, se_p = train_select_split(len(pos), n_select, seed)
    tr_n, se_n = train_select_split(len(neg), n_select, seed)
    per_layer: dict[int, float] = {}
    for layer in candidate_layers:
        per_layer[layer] = _score_layer(
            pos[tr_p, layer], neg[tr_n, layer], pos[se_p, layer], neg[se_n, layer], metric_fn
        )
    best = max(per_layer, key=lambda layer: per_layer[layer])
    return {"layer": best, "score": per_layer[best], "per_layer": per_layer, "metric": metric}


def select_position_layer_for_refusal(
    pos: np.ndarray,
    neg: np.ndarray,
    candidate_layers: list[int],
    n_select: int,
    seed: int,
    metric: str = "cohens_d",
) -> dict:
    """Pick the (span position, layer) best separating the classes on held-out data.

    ``pos`` / ``neg`` are ``[n_items, n_positions, n_layers, d]`` (the refusal span).
    Returns ``{"position", "layer", "score", "per_position": {pos: {layer: score}}}``.
    """
    metric_fn = _METRICS[metric]
    tr_p, se_p = train_select_split(len(pos), n_select, seed)
    tr_n, se_n = train_select_split(len(neg), n_select, seed)
    n_positions = pos.shape[1]
    per_position: dict[int, dict[int, float]] = {}
    best = {"position": -1, "layer": -1, "score": -np.inf}
    for p in range(n_positions):
        per_layer: dict[int, float] = {}
        for layer in candidate_layers:
            s = _score_layer(
                pos[tr_p, p, layer], neg[tr_n, p, layer],
                pos[se_p, p, layer], neg[se_n, p, layer], metric_fn,
            )
            per_layer[layer] = s
            if s > best["score"]:
                best = {"position": p, "layer": layer, "score": s}
        per_position[p] = per_layer
    return {
        "position": best["position"], "layer": best["layer"], "score": float(best["score"]),
        "per_position": per_position, "metric": metric,
    }
