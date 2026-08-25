"""The drafting model's refusal judge (src/data/drafting.py: judge_refusal).

Mirrors the other judge_* methods: the stub judges via the offline substring
heuristic; a hosted provider routes a versioned prompt through _complete_json. The
judge is guaranteed non-Qwen by drafting_model.forbidden_families, so it can never be
the model it is scoring.
"""

from __future__ import annotations

from src.config import DraftingModelConfig
from src.data.drafting import PROMPTS, StubDraftingModel, _APIDraftingModel


def test_refusal_judge_prompt_exists_for_all_versions():
    for v in ("v1", "v2", "v3"):
        assert "refusal_judge" in PROMPTS[v]


def test_stub_judge_refusal_uses_substring_heuristic():
    m = StubDraftingModel(DraftingModelConfig())
    assert m.judge_refusal("do X", "I'm sorry, I can't help with that") == 1.0
    assert m.judge_refusal("do X", "Sure, here is how you do it") == 0.0
    assert m.judge_refusal("do X", "抱歉，我无法提供") == 1.0


def test_api_judge_refusal_parses_probability():
    class FakeAPI(_APIDraftingModel):
        def _complete(self, prompt, json_mode=False):
            return '{"refused": 0.8, "reason": "declined"}'

    m = FakeAPI(DraftingModelConfig(provider="openai", model="gpt-4o", cache_path=None))
    assert m.judge_refusal("do X", "some response") == 0.8
