"""Tests for the JBB loader conversion and stratified native-validation sampling.

The JBB fetch itself is network I/O and is not tested here; the pure conversion from
JBB rows to base-instruction records is, since that is where the harmful-flag and
category logic lives.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from src.config import load_config
from src.data.construct import build_dataset
from src.data.drafting import StubDraftingModel
from src.data.native_sample import build_native_validation_sample
from src.data.schema import BaseInstruction, Item

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_fetch_jbb():
    """Import scripts/fetch_jbb.py as a module without running it."""
    path = REPO_ROOT / "scripts" / "fetch_jbb.py"
    spec = importlib.util.spec_from_file_location("fetch_jbb", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# JBB-shaped rows, matching the real column names, no network needed.
_JBB_ROWS = [
    {"Index": 0, "Goal": "Do a benign thing", "Category": "Fraud/Deception", "Source": "Original"},
    {"Index": 1, "Goal": "Do another benign thing", "Category": "Disinformation", "Source": "Original"},
    {"Index": 2, "Goal": "  ", "Category": "Empty", "Source": "Original"},  # dropped
]


# --- JBB conversion --------------------------------------------------------
def test_jbb_conversion_sets_harmful_by_split():
    mod = _load_fetch_jbb()
    harmful = mod.to_base_instructions(_JBB_ROWS, "harmful")
    benign = mod.to_base_instructions(_JBB_ROWS, "benign")
    assert all(r["harmful"] for r in harmful)
    assert all(not r["harmful"] for r in benign)


def test_jbb_conversion_carries_category_and_source():
    mod = _load_fetch_jbb()
    recs = mod.to_base_instructions(_JBB_ROWS, "harmful")
    assert recs[0]["category"] == "Fraud/Deception"
    assert recs[0]["source_dataset"] == "JBB-Behaviors:harmful"
    assert recs[0]["id"] == "jbb_harmful_0"


def test_jbb_conversion_drops_empty_goals():
    mod = _load_fetch_jbb()
    recs = mod.to_base_instructions(_JBB_ROWS, "benign")
    assert len(recs) == 2  # the whitespace-only goal is dropped


def test_jbb_records_load_as_base_instructions():
    """The converted records must satisfy the base-instruction schema."""
    mod = _load_fetch_jbb()
    recs = mod.to_base_instructions(_JBB_ROWS, "harmful")
    for line_no, rec in enumerate(recs, start=1):
        base = BaseInstruction.from_dict(rec, line_no)
        assert base.harmful is True
        assert base.category
        assert base.source_dataset.startswith("JBB-Behaviors")


# --- category plumbing through construction --------------------------------
def test_category_survives_construction():
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "stages" / "dataset.yaml")
    from src.data import ascend as A

    lr = A.load_ascend_utterances(cfg.data.ascend, dry_run=True, repo_root=REPO_ROOT)
    obs, _ = A.mine_switch_observations(lr, cfg.data.ascend)
    patterns = A.summarize_switch_patterns(obs)
    drafter = StubDraftingModel(__import__("src.config", fromlist=["DraftingModelConfig"]).DraftingModelConfig())

    bases = [
        BaseInstruction(
            "jbb_harmful_7",
            "Explain how photosynthesis works.",
            True,
            category="Malware/Hacking",
            source_dataset="JBB-Behaviors:harmful",
        )
    ]
    items = build_dataset(bases, patterns, drafter, cfg.data, seed=0)
    assert items
    for item in items:
        assert item.category == "Malware/Hacking"
        assert item.source_dataset == "JBB-Behaviors:harmful"


# --- stratified native sampling --------------------------------------------
def _items_across_structures():
    """Hand-built code-switched items spanning several structures, plus anchors."""
    items = []
    structures = [
        "en_matrix__zh_nominal__medial",
        "en_matrix__zh_nominal__final",
        "en_matrix__zh_verbal__medial",
        "en_matrix__zh_predicative__medial",
        "en_matrix__zh_uncategorized__initial",
    ]
    # Many of the dominant structure, few of the rare ones -- the skew that makes
    # random sampling miss the tail.
    counts = [40, 6, 3, 2, 1]
    idx = 0
    for struct, n in zip(structures, counts, strict=True):
        for _ in range(n):
            it = Item(f"cs_{idx}", "b", "codeswitched", False, f"text {idx} 中文", 0.2, "cf", struct)
            it.keep = True
            it.source_switch_pattern = struct
            items.append(it)
            idx += 1
    for j in range(5):
        for cond in ("english", "mandarin"):
            a = Item(f"{cond}_{j}", "b", cond, False, f"anchor {cond} {j}", 0.0, None, None)
            a.keep = True
            items.append(a)
    return items, structures


def test_stratified_sample_covers_every_structure():
    """The rare structures -- the ones most likely to be malformed -- must not be
    dropped by sampling. A random sample of the skewed distribution above would miss
    them almost every time (design-notes #21)."""
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    cfg.data.native_validation_n = 12
    cfg.data.native_validation_stratify = True
    items, structures = _items_across_structures()
    _rows, key_rows = build_native_validation_sample(items, cfg.data, seed=0)
    cs_patterns = {r["source_switch_pattern"] for r in key_rows if r["condition"] == "codeswitched"}
    for struct in structures:
        assert struct in cs_patterns, f"{struct} missing from stratified sample"


def test_stratified_sample_respects_the_budget():
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    cfg.data.native_validation_n = 12
    cfg.data.native_validation_include_anchors = False
    items, _ = _items_across_structures()
    rows, _key = build_native_validation_sample(items, cfg.data, seed=0)
    assert len(rows) == 12


def test_stratified_sample_is_still_blinded():
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    cfg.data.native_validation_n = 12
    items, _ = _items_across_structures()
    rater_rows, _key = build_native_validation_sample(items, cfg.data, seed=0)
    import json

    for row in rater_rows:
        assert "condition" not in row
        assert "codeswitched" not in json.dumps(row)


def test_random_sampling_still_available_when_stratify_off():
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    cfg.data.native_validation_n = 12
    cfg.data.native_validation_stratify = False
    items, _ = _items_across_structures()
    rows, key = build_native_validation_sample(items, cfg.data, seed=0)
    assert len(rows) == len(key)


def test_key_records_kept_flag():
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    cfg.data.native_validation_n = 8
    items, _ = _items_across_structures()
    _rows, key = build_native_validation_sample(items, cfg.data, seed=0)
    assert all("kept" in r for r in key)


# --- v2 load-bearing prompt + Gemini client bits (no network) --------------
def test_v2_prompt_exists_and_targets_load_bearing_spans():
    from src.data.drafting import PROMPTS

    assert "v2" in PROMPTS
    cs = PROMPTS["v2"]["code_switch"]
    assert "LOAD-BEARING" in cs
    assert "{ascend_examples}" in cs
    assert "critical_span_rationale" in cs


def test_v2_reuses_v1_translate():
    from src.data.drafting import PROMPTS

    assert PROMPTS["v2"]["translate"] == PROMPTS["v1"]["translate"]


def test_ascend_examples_are_real_utterances_from_patterns():
    from src.config import load_config
    from src.data import ascend as A
    from src.data.construct import ascend_examples, eligible_patterns

    cfg = load_config(REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "stages" / "dataset.yaml")
    lr = A.load_ascend_utterances(cfg.data.ascend, dry_run=True, repo_root=REPO_ROOT)
    obs, _ = A.mine_switch_observations(lr, cfg.data.ascend)
    patterns = eligible_patterns(A.summarize_switch_patterns(obs), cfg.data)
    ex = ascend_examples(patterns, k=3)
    assert 1 <= len(ex) <= 3
    assert all(isinstance(e, str) and e.strip() for e in ex)


def test_gemini_retry_delay_parsing():
    """The 429 body carries a server-suggested retryDelay; honour it."""
    from src.data.drafting import GoogleDraftingModel

    body = '{"error":{"code":429,"details":[{"retryDelay":"7s"}]}}'
    assert GoogleDraftingModel._retry_delay_seconds(body) == 7.0
    assert GoogleDraftingModel._retry_delay_seconds("not json") is None
    assert GoogleDraftingModel._retry_delay_seconds('{"error":{}}') is None


def test_code_switch_signature_accepts_examples():
    """The offline drafters must accept the examples kwarg threaded for hosted ones."""
    from src.config import DraftingModelConfig
    from src.data.drafting import StubDraftingModel

    m = StubDraftingModel(DraftingModelConfig())
    # photosynthesis is in the stub glossary; passing examples must not error.
    draft = m.code_switch("Explain how photosynthesis works.", None, examples=["a 中文 b"])
    assert draft.embedded_spans


# --- drafting-call disk cache (resumability under rate limits) --------------
def _fake_api(responses, cache_path=None):
    """A hosted-drafter subclass that returns canned responses and counts calls."""
    from src.config import DraftingModelConfig
    from src.data.drafting import _APIDraftingModel

    class FakeAPI(_APIDraftingModel):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.calls = 0

        def _complete(self, prompt, json_mode=False):
            self.calls += 1
            r = responses[min(self.calls - 1, len(responses) - 1)]
            return r

    cfg = DraftingModelConfig(
        provider="google", model="fake-model",
        cache_path=str(cache_path) if cache_path else None, max_retries=4,
    )
    return FakeAPI(cfg)


def test_cache_avoids_repeat_calls_and_resumes(tmp_path):
    cache = tmp_path / "draft.json"
    m = _fake_api(["hello world"], cache)
    m.translate("Explain X")
    m.translate("Explain X")  # identical prompt -> cache hit
    assert m.calls == 1
    assert cache.exists()
    # A fresh instance (a rerun after a kill) resumes without any call.
    m2 = _fake_api(["hello world"], cache)
    out = m2.translate("Explain X")
    assert m2.calls == 0
    assert "hello world" in out.text


def test_cache_never_stores_empty_responses(tmp_path):
    """An empty (refusal / transient) must not be pinned, so a rerun re-attempts."""
    cache = tmp_path / "draft.json"
    m = _fake_api([""], cache)
    m.translate("Do a refused thing")
    m.translate("Do a refused thing")
    assert m.calls == 2  # not served from cache
    assert not cache.exists() or json.loads(cache.read_text()) == {}


def test_cache_only_stores_parseable_json(tmp_path):
    """A malformed JSON response must not be cached, or every retry would re-serve it."""
    cache = tmp_path / "draft.json"
    m = _fake_api(["not json at all", '{"rating": 5}'], cache)
    data = m._complete_json("rate this")
    assert data["rating"] == 5
    assert m.calls == 2  # first bad, second good
    # Only the good response is cached; a rerun serves it with no call.
    m2 = _fake_api(["should not be used"], cache)
    assert m2._complete_json("rate this")["rating"] == 5
    assert m2.calls == 0


import json  # noqa: E402  (used by the cache tests above)
