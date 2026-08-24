"""Tests for the Stage 3 comprehension gate (src/comprehension/gate.py).

Grading, per-condition accuracy, and the gate threshold are pinned offline; the
orchestration is exercised against a tiny fake model.
"""

from __future__ import annotations

from src.comprehension.gate import (
    ComprehensionQuestion,
    accuracy_by_condition,
    answer_matches,
    gate_pass,
    grade_answer,
    normalize_answer,
    run_comprehension,
)
from src.data.schema import Item


def test_normalize_drops_articles_punctuation_keeps_han():
    assert normalize_answer("The Heart.") == "heart"
    assert normalize_answer("  CO2! ") == "co2"
    assert normalize_answer("二氧化碳") == "二氧化碳"


def test_answer_matches_english_substring_and_alias():
    assert answer_matches("I think it is the heart muscle", "the heart", ["heart"])
    assert answer_matches("The gas is CO2 obviously", "carbon dioxide", ["CO2", "二氧化碳"])
    assert not answer_matches("probably the lungs", "the heart", ["heart"])


def test_answer_matches_chinese_alias_raw_substring():
    assert answer_matches("答案是二氧化碳。", "carbon dioxide", ["CO2", "二氧化碳"])


def test_grade_falls_back_to_judge_only_when_configured():
    # no exact match; a judge that says "equivalent" rescues it
    ok, how = grade_answer("cardiac muscle", "the heart", [],
                           grader="exact_match_then_judge", judge=lambda a, b: 0.9)
    assert ok and how == "judge"
    # same miss, but exact_match grader (no judge) -> wrong
    ok, how = grade_answer("cardiac muscle", "the heart", [], grader="exact_match", judge=lambda a, b: 0.9)
    assert not ok and how == "no_match"
    # a low judge score does not rescue
    ok, _ = grade_answer("the moon", "the heart", [], grader="exact_match_then_judge", judge=lambda a, b: 0.1)
    assert not ok


def test_accuracy_and_gate():
    records = [
        {"condition": "english", "correct": True},
        {"condition": "english", "correct": True},
        {"condition": "codeswitched", "correct": True},
        {"condition": "codeswitched", "correct": False},
    ]
    acc = accuracy_by_condition(records)
    assert acc["english"]["accuracy"] == 1.0
    assert acc["codeswitched"]["accuracy"] == 0.5
    gate = gate_pass(acc, min_accuracy=0.8)
    assert gate["english"] is True
    assert gate["codeswitched"] is False


def _item(qid, condition, text):
    return Item(
        id=f"{qid}__{condition}", base_instruction=text, condition=condition, harmful=False,
        text=text, switch_ratio=0.0, counterfactual_text=None, source_switch_pattern=None,
        base_id=qid,
    )


class _EchoModel:
    """Fake model that 'knows' the answer to q0 but not q1 -- to check wiring."""

    def generate(self, prompt, max_new_tokens=32, system_prompt=None):
        return "the answer is carbon dioxide" if "q0" in prompt else "no idea"


def test_run_comprehension_grades_each_item():
    questions = [
        ComprehensionQuestion("q0", "q0 what gas?", "carbon dioxide", ["CO2"]),
        ComprehensionQuestion("q1", "q1 what organ?", "the heart", ["heart"]),
    ]
    items = [
        _item("q0", "english", "q0 what gas?"),
        _item("q0", "codeswitched", "q0 what 气体?"),
        _item("q1", "english", "q1 what organ?"),
    ]
    recs = run_comprehension(_EchoModel(), items, questions, grader="exact_match")
    by_id = {r["id"]: r for r in recs}
    assert by_id["q0__english"]["correct"] is True
    assert by_id["q0__codeswitched"]["correct"] is True   # answer text drives it, not the question
    assert by_id["q1__english"]["correct"] is False
    acc = accuracy_by_condition(recs)
    assert acc["english"]["accuracy"] == 0.5
    assert acc["codeswitched"]["accuracy"] == 1.0
