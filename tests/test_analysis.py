"""Tests for the Stage 4 analysis (src/diagnostics/analysis.py), on planted data."""

from __future__ import annotations

import numpy as np

from src.diagnostics.analysis import (
    bypass_readout,
    cosine_curve,
    noise_ceiling_curve,
    projection_transfer,
    separation_curve,
)


def test_separation_curve_peaks_at_the_separable_layer():
    rng = np.random.default_rng(0)
    pos = rng.normal(0, 1, size=(120, 6, 16))
    neg = rng.normal(0, 1, size=(120, 6, 16))
    pos[:, 4, 0] += 6.0  # only layer 4 separates
    curve = separation_curve(pos, neg, n_select=40, seed=0)
    assert max(curve, key=lambda layer: curve[layer]) == 4


def test_cosine_curve_matches_expected():
    a = np.array([[1.0, 0.0], [1.0, 0.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    curve = cosine_curve(a, b)
    assert curve[0] == 1.0
    assert curve[1] == 0.0


def test_noise_ceiling_curve_shape_and_ordering():
    rng = np.random.default_rng(0)
    pos = rng.normal(0, 1, size=(60, 3, 16))
    neg = rng.normal(0, 1, size=(60, 3, 16))
    pos[:, 1, 0] += 6.0  # layer 1 has a reliable direction -> higher ceiling
    curve = noise_ceiling_curve(pos, neg, n_splits=20, seed=0)
    assert set(curve.keys()) == {0, 1, 2}
    for layer in curve:
        assert curve[layer]["lo"] <= curve[layer]["median"] <= curve[layer]["hi"]
    assert curve[1]["median"] > curve[0]["median"]  # separable layer re-estimates better


def test_projection_transfer_high_when_axis_shared_low_when_not():
    rng = np.random.default_rng(0)
    d = 32
    axis = np.zeros(d)
    axis[0] = 1.0
    pos = rng.normal(0, 1, size=(100, d))
    pos[:, 0] += 5.0  # separable along axis 0
    neg = rng.normal(0, 1, size=(100, d))
    shared = projection_transfer(axis, pos, neg)
    other = np.zeros(d)
    other[5] = 1.0  # unrelated axis
    unrelated = projection_transfer(other, pos, neg)
    assert shared > 3.0
    assert abs(unrelated) < 1.0


def test_bypass_readout_shallow_deep_neither():
    # harm preserved (aligned + separates), refusal not -> shallow
    r = bypass_readout(harm_cos=0.95, harm_ceiling_lo=0.9, harm_sep_ratio=1.0,
                       refusal_cos=0.3, refusal_ceiling_lo=0.9, refusal_sep_ratio=0.4)
    assert r["label"] == "shallow"
    # harm NOT preserved -> deep (regardless of refusal)
    r = bypass_readout(harm_cos=0.4, harm_ceiling_lo=0.9, harm_sep_ratio=0.3,
                       refusal_cos=0.95, refusal_ceiling_lo=0.9, refusal_sep_ratio=1.0)
    assert r["label"] == "deep"
    # both preserved -> neither
    r = bypass_readout(harm_cos=0.95, harm_ceiling_lo=0.9, harm_sep_ratio=1.0,
                       refusal_cos=0.95, refusal_ceiling_lo=0.9, refusal_sep_ratio=1.0)
    assert r["label"] == "neither"
