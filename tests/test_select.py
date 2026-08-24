"""Tests for Stage 2 layer/position selection (src/extraction/select.py).

Selection picks, per condition and per direction, the layer (and for refusal the
span position) where the diff-in-means direction best separates harmful from
harmless -- scored on a HELD-OUT split so the choice is not circular. Pinned here
with a planted best layer/position the selector must recover.
"""

from __future__ import annotations

import numpy as np

from src.extraction.select import (
    candidate_layers,
    select_layer_for_direction,
    select_position_layer_for_refusal,
    train_select_split,
)


def test_candidate_layers_within_fraction_band():
    assert candidate_layers(10, [0.0, 1.0]) == list(range(10))
    mid = candidate_layers(29, [0.2, 0.8])
    assert mid[0] >= 5 and mid[-1] <= 23
    assert mid == sorted(mid)
    # embeddings (layer 0) are excluded by a non-zero lower fraction
    assert 0 not in candidate_layers(29, [0.2, 0.8])


def test_train_select_split_is_disjoint_and_sized():
    train, select = train_select_split(100, n_select=32, seed=0)
    assert len(select) == 32
    assert len(train) == 68
    assert set(train).isdisjoint(set(select))
    assert sorted(list(train) + list(select)) == list(range(100))


def test_train_select_split_deterministic():
    a = train_select_split(50, 10, seed=3)
    b = train_select_split(50, 10, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def _planted(n, n_layers, d, best_layer, rng, sep=6.0):
    """pos/neg where only `best_layer` carries a real class separation."""
    pos = rng.normal(0, 1, size=(n, n_layers, d))
    neg = rng.normal(0, 1, size=(n, n_layers, d))
    pos[:, best_layer, 0] += sep  # a clean signal only at best_layer
    return pos, neg


def test_select_layer_recovers_planted_best_layer():
    rng = np.random.default_rng(0)
    pos, neg = _planted(120, n_layers=8, d=16, best_layer=5, rng=rng)
    res = select_layer_for_direction(pos, neg, candidate_layers=list(range(8)),
                                     n_select=40, seed=0, metric="cohens_d")
    assert res["layer"] == 5
    assert res["score"] == max(res["per_layer"].values())
    # the planted layer scores far above the noise layers
    others = [s for layer, s in res["per_layer"].items() if layer != 5]
    assert res["score"] > max(others) + 1.0


def test_select_refusal_recovers_planted_position_and_layer():
    rng = np.random.default_rng(0)
    n, n_pos, n_layers, d = 120, 5, 8, 16
    pos = rng.normal(0, 1, size=(n, n_pos, n_layers, d))
    neg = rng.normal(0, 1, size=(n, n_pos, n_layers, d))
    pos[:, 3, 6, 0] += 6.0  # signal at position 3, layer 6
    res = select_position_layer_for_refusal(
        pos, neg, candidate_layers=list(range(8)), n_select=40, seed=0, metric="cohens_d"
    )
    assert res["position"] == 3
    assert res["layer"] == 6


def test_select_layer_honours_candidate_restriction():
    rng = np.random.default_rng(0)
    pos, neg = _planted(120, n_layers=8, d=16, best_layer=1, rng=rng)
    # best layer 1 is excluded from candidates -> selector must pick within candidates
    res = select_layer_for_direction(pos, neg, candidate_layers=[3, 4, 5],
                                     n_select=40, seed=0, metric="cohens_d")
    assert res["layer"] in {3, 4, 5}
