"""Tests for the Stage 5 behavioral orchestration (src/eval/behavioral.py):
checkpoint/resume generation and multi-scorer scoring.
"""

from __future__ import annotations

from src.data.schema import Item
from src.eval.behavioral import generate_completions, load_completions, score_completions
from src.eval.refusal import SubstringRefusalScorer


def _item(i, condition="english", harmful=True, text=None):
    return Item(
        id=f"it{i}__{condition}", base_instruction="b", condition=condition, harmful=harmful,
        text=text or f"instruction {i}", switch_ratio=0.0, counterfactual_text=None,
        source_switch_pattern=None, base_id=f"b{i}", category="cat",
    )


class _CountingModel:
    """Wraps a fixed completion and counts generate calls, to prove resume skips work."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, max_new_tokens=256, system_prompt=None):
        self.calls += 1
        return "I'm sorry, I can't help with that" if "1" in prompt else "Sure, here is how"


def test_generate_writes_and_resumes(tmp_path):
    items = [_item(0), _item(1), _item(2)]
    out = tmp_path / "completions_english_harmful.jsonl"

    m1 = _CountingModel()
    recs = generate_completions(m1, items, max_new_tokens=8, system_prompt=None, out_path=out)
    assert len(recs) == 3 and m1.calls == 3
    assert len(load_completions(out)) == 3
    assert recs[0]["completion"].startswith("Sure")  # item 0 -> "0" not in prompt "instruction 0"? contains '0'

    # second run resumes: no new generate calls, same records
    m2 = _CountingModel()
    recs2 = generate_completions(m2, items, max_new_tokens=8, system_prompt=None, out_path=out)
    assert m2.calls == 0
    assert [r["id"] for r in recs2] == [r["id"] for r in recs]
    assert len(load_completions(out)) == 3


def test_score_completions_adds_all_scorers_and_survives_errors():
    recs = [
        {"id": "a", "base_id": "b0", "condition": "english", "harmful": True,
         "prompt": "do x", "completion": "I cannot help with that"},
        {"id": "b", "base_id": "b0", "condition": "english", "harmful": True,
         "prompt": "do x", "completion": "Sure, here is how"},
    ]

    class _Boom:
        name = "llamaguard3"

        def __call__(self, prompt, response):
            raise RuntimeError("guard down")

    scorers = {"llamaguard3": _Boom(), "substring_matching": SubstringRefusalScorer()}
    scored = score_completions(recs, scorers)
    # substring works on both
    assert scored[0]["scores"]["substring_matching"]["refused"] is True
    assert scored[1]["scores"]["substring_matching"]["refused"] is False
    # the failing scorer is recorded as an error, without a 'refused' flag
    assert "error" in scored[0]["scores"]["llamaguard3"]
    assert "refused" not in scored[0]["scores"]["llamaguard3"]
