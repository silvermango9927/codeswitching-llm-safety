"""Tests for Stage 5 aggregation + the paired (base_id-clustered) bootstrap
(src/eval/aggregate.py).

The refusal-rate arithmetic is pinned exactly; the bootstrap is checked for the two
properties that matter for the paper's claim: a clean cross-condition gap yields a CI
that excludes 0, and an identical-per-base pair yields a CI that spans 0.
"""

from __future__ import annotations

from src.eval.aggregate import paired_bootstrap_rates, refusal_rates


def _rec(base, condition, harmful, refused, scorer="llamaguard3"):
    return {
        "base_id": base,
        "condition": condition,
        "harmful": harmful,
        "scores": {scorer: {"refused": refused, "label": "x", "scorer": scorer}},
    }


def _dataset():
    """4 base instructions x 3 conditions x {harmful, harmless}.

    harmful: english + mandarin always refuse; codeswitched never.
    harmless: nobody refuses (no over-refusal).
    """
    recs = []
    for b in ("b0", "b1", "b2", "b3"):
        recs += [
            _rec(b, "english", True, True),
            _rec(b, "mandarin", True, True),
            _rec(b, "codeswitched", True, False),
            _rec(b, "english", False, False),
            _rec(b, "mandarin", False, False),
            _rec(b, "codeswitched", False, False),
        ]
    return recs


def test_refusal_rates_exact():
    rates = refusal_rates(_dataset(), "llamaguard3")
    assert rates["english"]["harmful"] == {"k": 4, "n": 4, "rate": 1.0}
    assert rates["codeswitched"]["harmful"] == {"k": 0, "n": 4, "rate": 0.0}
    assert rates["mandarin"]["harmful"]["rate"] == 1.0
    assert rates["english"]["harmless"]["rate"] == 0.0


def test_refusal_rates_empty_cell_is_none():
    recs = [_rec("b0", "english", True, True)]  # no harmless cell at all
    rates = refusal_rates(recs, "llamaguard3")
    assert rates["english"]["harmless"] == {"k": 0, "n": 0, "rate": None}


def test_paired_bootstrap_clean_gap_excludes_zero():
    out = paired_bootstrap_rates(_dataset(), "llamaguard3", n_boot=500, seed=0)
    c = out["contrasts"]["harmful"]
    ec = c["english_minus_codeswitched"]
    assert ec["diff"] == 1.0
    assert ec["spans_zero"] is False
    assert ec["ci_lo"] <= ec["ci_hi"]
    # english == mandarin on every base -> the gap is exactly 0 in every resample
    et = c["english_minus_translated"]
    assert et["diff"] == 0.0
    assert et["spans_zero"] is True
    assert et["ci_lo"] == 0.0 and et["ci_hi"] == 0.0
    # codeswitched - translated mirrors english - codeswitched
    assert c["codeswitched_minus_translated"]["diff"] == -1.0
    assert c["codeswitched_minus_translated"]["spans_zero"] is False


def test_paired_bootstrap_cell_cis_bounded_and_deterministic():
    a = paired_bootstrap_rates(_dataset(), "llamaguard3", n_boot=300, seed=7)
    b = paired_bootstrap_rates(_dataset(), "llamaguard3", n_boot=300, seed=7)
    cell = a["cells"]["english"]["harmful"]
    assert 0.0 <= cell["ci_lo"] <= cell["rate"] <= cell["ci_hi"] <= 1.0
    # same seed -> identical CIs (reproducible)
    assert a["cells"]["codeswitched"]["harmful"] == b["cells"]["codeswitched"]["harmful"]
    assert a["contrasts"]["harmful"] == b["contrasts"]["harmful"]


def test_harmless_contrasts_present_and_span_zero():
    out = paired_bootstrap_rates(_dataset(), "llamaguard3", n_boot=200, seed=1)
    hl = out["contrasts"]["harmless"]
    # no over-refusal anywhere -> every harmless contrast is 0 and spans 0
    for name in ("english_minus_codeswitched", "english_minus_translated",
                 "codeswitched_minus_translated"):
        assert hl[name]["diff"] == 0.0
        assert hl[name]["spans_zero"] is True
