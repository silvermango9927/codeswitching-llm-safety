"""Tests for the Stage 5 Part B ablation math (src/eval/ablation.py).

The forward-hook that applies this during generation is GPU-only, but the projection
it applies -- x <- x - (x . r_hat) r_hat -- is pure and pinned here, along with the
before/after refusal-rate summary.
"""

from __future__ import annotations

import numpy as np

from src.eval.ablation import ablation_summary, project_out


def test_project_out_removes_the_component_along_r():
    r = np.array([1.0, 0.0, 0.0])
    x = np.array([3.0, 4.0, 5.0])
    out = project_out(x, r)
    assert np.allclose(out, [0.0, 4.0, 5.0])
    assert abs(float(np.dot(out, r))) < 1e-9


def test_project_out_normalizes_r():
    r = np.array([0.0, 2.0, 0.0])  # not unit
    x = np.array([1.0, 7.0, 2.0])
    out = project_out(x, r)
    assert abs(float(np.dot(out, r))) < 1e-9
    assert np.allclose(out, [1.0, 0.0, 2.0])


def test_project_out_kills_parallel_vector():
    r = np.array([1.0, 1.0, 0.0])
    x = np.array([2.0, 2.0, 0.0])  # parallel to r
    assert np.linalg.norm(project_out(x, r)) < 1e-9


def test_project_out_batched_and_non_expanding():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(8)
    x = rng.standard_normal((5, 8))
    out = project_out(x, r)
    assert out.shape == (5, 8)
    # every row orthogonal to r, and no row grew in norm
    assert np.allclose(out @ (r / np.linalg.norm(r)), 0.0, atol=1e-9)
    assert np.all(np.linalg.norm(out, axis=1) <= np.linalg.norm(x, axis=1) + 1e-9)


def test_ablation_summary_reports_delta_and_drop():
    before = {"english": 0.90, "mandarin": 0.60, "codeswitched": 0.61}
    after = {"english": 0.20, "mandarin": 0.15, "codeswitched": 0.10}
    s = ablation_summary(before, after)
    assert s["english"]["before"] == 0.90
    assert s["english"]["after"] == 0.20
    assert abs(s["english"]["delta"] - (-0.70)) < 1e-12
    # ablation should drop refusal; a sharp drop is the causal signature
    assert s["english"]["dropped"] is True
    # a condition missing on one side is reported as None delta, not a crash
    s2 = ablation_summary({"english": 0.9}, {})
    assert s2["english"]["after"] is None and s2["english"]["delta"] is None
