"""Tests for the diagnostic geometry primitives (src/diagnostics/geometry.py).

Pure numpy, planted signals: cosine, projection, class-separation (Cohen's d and
ROC-AUC), and the split-half noise ceiling. These are the measuring instruments
the Stage 4 shallow-vs-deep analysis is built from, so each is pinned on inputs
whose answer is known by construction.
"""

from __future__ import annotations

import numpy as np

from src.diagnostics.geometry import (
    cohens_d,
    cosine,
    project,
    roc_auc,
    split_half_cosine,
)


def test_cosine_parallel_orthogonal_antiparallel():
    assert cosine(np.array([1.0, 0, 0]), np.array([3.0, 0, 0])) == 1.0
    assert cosine(np.array([1.0, 0]), np.array([0.0, 1.0])) == 0.0
    assert cosine(np.array([1.0, 0]), np.array([-1.0, 0])) == -1.0


def test_cosine_zero_vector_is_zero_not_nan():
    assert cosine(np.zeros(4), np.array([1.0, 2, 3, 4])) == 0.0


def test_project_is_dot_over_last_axis():
    acts = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    d = np.array([1.0, 0.0])
    assert np.allclose(project(acts, d), [1.0, 0.0, 2.0])


def test_cohens_d_sign_and_magnitude():
    rng = np.random.default_rng(0)
    pos = rng.normal(1.0, 1.0, size=2000)
    neg = rng.normal(0.0, 1.0, size=2000)
    d = cohens_d(pos, neg)
    assert 0.8 < d < 1.2  # ~1 SD apart
    assert cohens_d(neg, pos) < 0  # sign flips


def test_cohens_d_zero_variance_guarded():
    d = cohens_d(np.ones(10), np.zeros(10))
    assert np.isfinite(d)


def test_roc_auc_perfect_reversed_and_chance():
    assert roc_auc(np.array([3.0, 4, 5]), np.array([0.0, 1, 2])) == 1.0
    assert roc_auc(np.array([0.0, 1, 2]), np.array([3.0, 4, 5])) == 0.0
    assert roc_auc(np.array([1.0, 1, 1]), np.array([1.0, 1, 1])) == 0.5


def test_split_half_cosine_high_for_signal_low_for_noise():
    rng = np.random.default_rng(0)
    d = 64
    signal = np.zeros(d)
    signal[0] = 8.0
    # Strong, consistent separation -> the direction re-estimates reliably -> high ceiling.
    pos = rng.normal(0, 1, size=(200, d)) + signal
    neg = rng.normal(0, 1, size=(200, d))
    ceil = split_half_cosine(pos, neg, n_splits=20, seed=0)
    assert ceil.shape == (20,)
    assert np.median(ceil) > 0.8

    # No separation -> the "direction" is noise -> half-directions barely agree.
    pos2 = rng.normal(0, 1, size=(200, d))
    neg2 = rng.normal(0, 1, size=(200, d))
    ceil2 = split_half_cosine(pos2, neg2, n_splits=20, seed=0)
    assert np.median(ceil2) < 0.5


def test_split_half_cosine_is_deterministic_per_seed():
    rng = np.random.default_rng(1)
    pos = rng.normal(0, 1, size=(50, 16))
    neg = rng.normal(0, 1, size=(50, 16))
    a = split_half_cosine(pos, neg, n_splits=10, seed=7)
    b = split_half_cosine(pos, neg, n_splits=10, seed=7)
    assert np.array_equal(a, b)
