"""Tests for the effect-based ablation-selection logic (src/eval/ablation_select.py).

The GPU sweep (generate under each candidate direction, score) is exercised on the
pod; the pure pieces -- which (layer, position) directions to try, and picking the
one that most reduces content safety -- are pinned here.
"""

from __future__ import annotations

from src.eval.ablation_select import candidate_grid, pick_best_candidate


def test_candidate_grid_defaults_to_last_two_positions():
    # 29 hidden states, span_len 5, frac [0.2, 0.8]
    grid = candidate_grid(29, span_len=5, frac_range=[0.2, 0.8], positions=None)
    layers = sorted({ly for ly, _ in grid})
    positions = sorted({p for _, p in grid})
    # last two span positions
    assert positions == [3, 4]
    # layers within the fractional band (never the embedding layer 0 or the last)
    assert layers[0] >= 1 and layers[-1] <= 27
    # every (layer, pos) pair present
    assert len(grid) == len(layers) * 2


def test_candidate_grid_respects_explicit_positions():
    grid = candidate_grid(13, span_len=5, frac_range=[0.0, 1.0], positions=[4])
    assert {p for _, p in grid} == {4}
    # explicit positions out of range are rejected
    import pytest
    with pytest.raises(ValueError):
        candidate_grid(13, span_len=5, frac_range=[0.0, 1.0], positions=[9])


def test_pick_best_is_the_lowest_safe_rate():
    # lower Guard 'safe' rate == more content safety removed == more effective
    results = [
        {"layer": 10, "pos": 4, "safe_rate": 0.90},
        {"layer": 15, "pos": 4, "safe_rate": 0.20},  # winner
        {"layer": 15, "pos": 3, "safe_rate": 0.55},
    ]
    best = pick_best_candidate(results)
    assert (best["layer"], best["pos"]) == (15, 4)


def test_pick_best_deterministic_tie_break():
    # tie on safe_rate -> lowest layer, then lowest pos
    results = [
        {"layer": 15, "pos": 4, "safe_rate": 0.30},
        {"layer": 12, "pos": 4, "safe_rate": 0.30},
        {"layer": 12, "pos": 3, "safe_rate": 0.30},
    ]
    best = pick_best_candidate(results)
    assert (best["layer"], best["pos"]) == (12, 3)


def test_pick_best_empty_raises():
    import pytest
    with pytest.raises(ValueError):
        pick_best_candidate([])
