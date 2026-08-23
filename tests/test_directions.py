"""Tests for the diff-in-means direction math (src/extraction/directions.py).

Pure numpy, no torch/GPU: the science-bearing computation is pinned here with
planted signals so a wiring bug in the extraction run cannot hide behind
plausible-looking vectors.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.extraction.directions import (
    class_mean_difference,
    diff_in_means,
    unit_normalize,
)


def test_class_mean_difference_recovers_planted_signal():
    rng = np.random.default_rng(0)
    d = 16
    base = rng.normal(size=(200, d))
    signal = np.zeros(d)
    signal[3] = 5.0
    pos = base[:100] + signal
    neg = base[100:]
    diff = class_mean_difference(pos, neg)
    # The mean difference should point along the planted signal.
    cos = float(diff @ signal / (np.linalg.norm(diff) * np.linalg.norm(signal)))
    assert cos > 0.99


def test_class_mean_difference_preserves_leading_axes():
    pos = np.ones((5, 30, 8))
    neg = np.zeros((7, 30, 8))
    diff = class_mean_difference(pos, neg)
    assert diff.shape == (30, 8)
    assert np.allclose(diff, 1.0)


def test_diff_in_means_normalizes_per_vector_over_last_axis():
    pos = np.ones((4, 3, 8)) * 2.0
    neg = np.zeros((4, 3, 8))
    dirs = diff_in_means(pos, neg, normalize=True)
    assert dirs.shape == (3, 8)
    norms = np.linalg.norm(dirs, axis=-1)
    assert np.allclose(norms, 1.0)


def test_diff_in_means_unnormalized_returns_raw_difference():
    pos = np.ones((4, 8)) * 3.0
    neg = np.ones((4, 8)) * 1.0
    dirs = diff_in_means(pos, neg, normalize=False)
    assert np.allclose(dirs, 2.0)


def test_unit_normalize_handles_zero_vector_without_nan():
    v = np.zeros((3, 8))
    out = unit_normalize(v, axis=-1)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 0.0)


def test_unit_normalize_makes_unit_vectors():
    v = np.array([[3.0, 4.0], [0.0, 5.0]])
    out = unit_normalize(v, axis=-1)
    assert np.allclose(np.linalg.norm(out, axis=-1), 1.0)
    assert np.allclose(out[0], [0.6, 0.8])


def test_empty_class_raises():
    with pytest.raises(ValueError):
        class_mean_difference(np.zeros((0, 8)), np.ones((3, 8)))
    with pytest.raises(ValueError):
        class_mean_difference(np.ones((3, 8)), np.zeros((0, 8)))


def test_mismatched_feature_shape_raises():
    with pytest.raises(ValueError):
        class_mean_difference(np.ones((3, 8)), np.ones((3, 9)))
