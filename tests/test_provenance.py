"""Tests for the freeze/provenance integrity logic (src/provenance.py)."""

from __future__ import annotations

from src.provenance import fingerprint, verify_against_provenance


def test_fingerprint_is_order_independent_and_content_sensitive():
    a = [{"path": "x", "sha256": "aa"}, {"path": "y", "sha256": "bb"}]
    b = [{"path": "y", "sha256": "bb"}, {"path": "x", "sha256": "aa"}]
    assert fingerprint(a) == fingerprint(b)              # order does not matter
    c = [{"path": "x", "sha256": "aa"}, {"path": "y", "sha256": "bc"}]
    assert fingerprint(a) != fingerprint(c)              # one changed hash flips it


def test_verify_matches_on_basename_and_hash_prefix():
    # frozen records full sha256; provenance (from the causal report) records a prefix
    frozen = [{"path": "artifacts/a/completions_english.jsonl", "sha256": "9c05bca2f1fb0332dead"}]
    prov = [{"file": "/workspace/x/completions_english.jsonl", "sha256": "9c05bca2f1fb0332"}]
    res = verify_against_provenance(frozen, prov)
    assert res[0]["status"] == "match"
    assert res[0]["matched_path"].endswith("completions_english.jsonl")


def test_verify_flags_mismatch_and_missing():
    frozen = [{"path": "artifacts/a/completions_english.jsonl", "sha256": "ffff0000"}]
    prov = [
        {"file": "/pod/completions_english.jsonl", "sha256": "9c05bca2"},   # basename match, hash differs
        {"file": "/pod/completions_translated.jsonl", "sha256": "abcd"},    # basename absent
    ]
    res = {r["file"].split("/")[-1]: r["status"] for r in verify_against_provenance(frozen, prov)}
    assert res["completions_english.jsonl"] == "mismatch"
    assert res["completions_translated.jsonl"] == "not_found"


def test_verify_all_match_returns_true_via_helper():
    frozen = [{"path": "d/f.jsonl", "sha256": "abcdef123456"}]
    prov = [{"file": "/pod/f.jsonl", "sha256": "abcdef12"}]
    res = verify_against_provenance(frozen, prov)
    assert all(r["status"] == "match" for r in res)
