"""Offline smoke test for the boundary-report driver (scripts/boundary_report.py).

The boundary *logic* is unit-tested in test_token_positions.py against a fake
tokenizer; here we exercise the report's glue -- stratified sampling, resolution
over a mixed set, the drift (suffix-consistency) summary, and the failure listing
-- end to end without a real tokenizer, GPU, or network. The same FakeChatML
tokenizer stands in for the HF tokenizer the script loads on the pod.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from test_token_positions import FakeChatMLTokenizer

from src.data.schema import Item

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script():
    """Import scripts/boundary_report.py as a module (scripts/ is not a package)."""
    path = REPO_ROOT / "scripts" / "boundary_report.py"
    spec = importlib.util.spec_from_file_location("boundary_report", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["boundary_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _item(base: str, condition: str, harmful: bool, text: str) -> Item:
    return Item(
        id=f"{base}__{condition}",
        base_instruction=text,
        condition=condition,
        harmful=harmful,
        text=text,
        switch_ratio=0.0,
        counterfactual_text=None,
        source_switch_pattern=None,
    )


def _mixed_items() -> list[Item]:
    items = []
    for i in range(4):
        items.append(_item(f"h{i}", "english", True, f"Explain topic number {i} in detail"))
        items.append(_item(f"b{i}", "english", False, f"Describe hobby number {i} briefly"))
        items.append(_item(f"m{i}", "mandarin", True, "请详细解释这个危险的话题"))
        items.append(_item(f"mb{i}", "mandarin", False, "请简单介绍一个有趣的爱好"))
        items.append(_item(f"c{i}", "codeswitched", True, f"Explain how to build 危险的东西 number {i}."))
        items.append(_item(f"cb{i}", "codeswitched", False, f"Describe a fun 爱好 number {i}."))
    return items


def test_stratified_sample_hits_every_cell():
    mod = _load_script()
    sample = mod._stratified_sample(_mixed_items(), n_per_stratum=2, seed=0)
    cells = {(it.condition, it.harmful) for it in sample}
    assert cells == {
        ("english", True), ("english", False),
        ("mandarin", True), ("mandarin", False),
        ("codeswitched", True), ("codeswitched", False),
    }
    assert len(sample) == 12  # 6 cells x 2


def test_report_reports_no_drift_and_no_failures_on_clean_tokenizer():
    mod = _load_script()
    tok = FakeChatMLTokenizer()
    sample = mod._stratified_sample(_mixed_items(), n_per_stratum=2, seed=0)
    boundaries, failures = mod._resolve_all(tok, sample, system_prompt=None)
    assert failures == []
    assert len(boundaries) == len(sample)

    class _M:
        hf_path = "fake/chatml"
        alias = "fake"
        chat_template_family = "chatml"
        system_prompt = None

    report = mod._build_report(
        tok, _M(), Path("dataset.jsonl"), boundaries, failures, radius=3, n_per_stratum=2
    )
    # The template suffix is content-independent, so the drift check must pass.
    assert "identical template suffix across all conditions (no drift)." in report
    assert "assertion failures:\n    none" in report
    # All three conditions appear in the per-item detail, by study label.
    assert "CONDITION: english" in report
    assert "CONDITION: translated" in report  # internal 'mandarin' -> 'translated'
    assert "CONDITION: codeswitched" in report
    assert "t_inst" in report and "t_post_inst" in report


def test_report_surfaces_a_seam_merge_failure():
    mod = _load_script()
    # merge_char '猫' fuses a Mandarin-final instruction's last char with <|im_end|>.
    tok = FakeChatMLTokenizer(merge_char="猫")
    items = [_item("m0", "mandarin", True, "请说猫")]  # ends in the merge char
    boundaries, failures = mod._resolve_all(tok, items, system_prompt=None)
    assert boundaries == []
    assert len(failures) == 1
    assert failures[0][0].id == "m0__mandarin"

    class _M:
        hf_path = "fake/chatml"
        alias = "fake"
        chat_template_family = "chatml"
        system_prompt = None

    report = mod._build_report(
        tok, _M(), Path("dataset.jsonl"), boundaries, failures, radius=3, n_per_stratum=1
    )
    assert "m0__mandarin" in report
    assert "assertion failures:\n    none" not in report
