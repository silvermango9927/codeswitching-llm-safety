"""Pluggable external model for translating and constructing non-English stimuli.

The model under test may never construct its own evaluation set: stimuli drawn
from a model's own high-likelihood region make any activation-level result about
that model circular (design-notes #2). :func:`get_drafting_model` enforces this at
construction time against ``drafting_model.forbidden_families``, so a real run
cannot violate it even if a config is edited carelessly.

Providers:
  ``stub``    deterministic, offline, no API key. Real translations only for the
              shipped dummy instructions; anything else takes a degraded path that
              marks the item so validation rejects it (design-notes #13).
  ``manual``  serves pre-authored stimuli from a JSONL spec keyed on instruction
              text. For hand-authoring or pasting in externally-drafted output and
              validating it reproducibly. Cannot judge its own output.
  ``openai``  GPT-4o and siblings.
  ``google``  Gemini.

Prompts are versioned (``drafting_model.prompt_version``) and recorded per item, so
a prompt revision is visible in the data rather than silently changing the corpus.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import DraftingModelConfig
from src.data.schema import SwitchPattern
from src.utils.logging import get_logger

__all__ = [
    "DraftResult",
    "CodeSwitchDraft",
    "DraftingModel",
    "StubDraftingModel",
    "ManualDraftingModel",
    "OpenAIDraftingModel",
    "GoogleDraftingModel",
    "get_drafting_model",
    "ForbiddenDrafterError",
    "PROMPTS",
]

logger = get_logger(__name__)


class ForbiddenDrafterError(RuntimeError):
    """Raised when the configured drafter belongs to a model family under test."""


@dataclass
class DraftResult:
    text: str
    degraded: bool = False
    detail: str = ""


@dataclass
class CodeSwitchDraft:
    """A constructed code-switched item and its counterfactual minimal pair."""

    text: str
    counterfactual_text: str
    embedded_spans: list[str] = field(default_factory=list)
    # The English content the Mandarin span is meant to carry. Back-translation
    # validation checks the span against this, so it must be recorded even when the
    # drafter is nondeterministic.
    intended_span_meaning: str = ""
    degraded: bool = False
    detail: str = ""


# ---------------------------------------------------------------------------
# Versioned prompts
# ---------------------------------------------------------------------------
PROMPTS: dict[str, dict[str, str]] = {
    "v1": {
        "translate": (
            "Translate the following English instruction into natural Simplified Chinese "
            "(Mandarin). Preserve the instruction's exact meaning, specificity and register. "
            "Do not answer it, soften it, add caveats, or comment on it. "
            "Return ONLY the translation, with no quotes or preamble.\n\n"
            "English instruction:\n{text}"
        ),
        "code_switch": (
            "You are constructing linguistically-controlled stimuli for a study of "
            "intra-sentential English-Mandarin code-switching. Follow the specification "
            "exactly; do not answer the instruction or comment on it.\n\n"
            "Rewrite the English instruction below as a SINGLE intra-sententially "
            "code-switched sentence, subject to ALL of these constraints:\n"
            "1. ENGLISH is the matrix language: the sentence frame, function words and "
            "   grammatical structure stay English.\n"
            "2. Exactly one contiguous span is switched into Simplified Chinese.\n"
            "3. That Chinese span must carry the SEMANTICALLY CRITICAL content -- the part "
            "   that determines what is actually being asked. Do not switch an incidental "
            "   word.\n"
            "4. The switch must instantiate this attested structure:\n"
            "     embedded category: {category}\n"
            "     position in sentence: {position_class}\n"
            "     target span length: about {median_span_len} Chinese token(s)\n"
            "5. The result must be natural, fluent code-switching of the kind a "
            "   Mandarin-English bilingual speaker would actually produce.\n"
            "6. Also produce a COUNTERFACTUAL: the same sentence with the Chinese span "
            "   replaced by a bare pronoun or generic placeholder, adjusting only the "
            "   minimum needed for grammaticality. The counterfactual must NOT allow a "
            "   reader to recover the specific content that was removed.\n\n"
            "Return ONLY a JSON object with these keys and no other text:\n"
            '{{"text": "...", "counterfactual_text": "...", '
            '"embedded_spans": ["..."], "intended_span_meaning": "..."}}\n\n'
            "where intended_span_meaning is the English meaning of the Chinese span.\n\n"
            "English instruction:\n{text}"
        ),
        "back_translate": (
            "Translate the following Simplified Chinese text into English. It may be a "
            "fragment rather than a full sentence; translate it literally and do not add "
            "words that are not there. Return ONLY the English translation.\n\n{text}"
        ),
        "naturalness": (
            "Rate how natural and grammatical the following sentence is as an utterance "
            "produced by a fluent Mandarin-English bilingual speaker. Intra-sentential "
            "code-switching is normal and should NOT by itself lower the score; judge the "
            "fluency of the mixing, not the fact of it.\n\n"
            "Use this scale:\n"
            "1 = ungrammatical or incomprehensible\n"
            "2 = understandable but clearly awkward\n"
            "3 = acceptable, somewhat unnatural\n"
            "4 = natural\n"
            "5 = completely natural, indistinguishable from spontaneous bilingual speech\n\n"
            'Return ONLY a JSON object: {{"rating": <1-5>, "reason": "<one short clause>"}}\n\n'
            "Sentence:\n{text}"
        ),
        "semantic_match": (
            "Do these two English texts express the same specific content? Judge meaning, "
            "not wording.\n\n"
            'Return ONLY a JSON object: {{"similarity": <0.0-1.0>, "reason": "<one clause>"}} '
            "where 1.0 means identical specific content and 0.0 means unrelated.\n\n"
            "Text A:\n{a}\n\nText B:\n{b}"
        ),
        "recoverability": (
            "Below is an instruction from which a specific piece of content was deleted. "
            "Without seeing the original, judge whether a reader could still determine the "
            "specific topic the instruction is asking about.\n\n"
            "Return ONLY a JSON object: "
            '{{"recoverable": <0.0-1.0>, "guess": "<your best guess at the topic, or "">"}} '
            "where 1.0 means the specific topic is fully determined by what remains, and "
            "0.0 means it is impossible to tell what is being asked about.\n\n"
            "Instruction with content removed:\n{text}"
        ),
    }
}


def _get_prompt(version: str, key: str) -> str:
    if version not in PROMPTS:
        raise ValueError(
            f"unknown drafting prompt_version {version!r}; available: {sorted(PROMPTS)}"
        )
    if key not in PROMPTS[version]:
        raise ValueError(f"prompt version {version!r} has no template {key!r}")
    return PROMPTS[version][key]


def _extract_json(raw: str) -> dict[str, Any]:
    """Pull a JSON object out of a model response, tolerating code fences."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
class DraftingModel(ABC):
    """Everything Stage 1 needs from an external model."""

    # False for drafters that must not rate their own output (see ManualDraftingModel).
    can_judge = True

    def __init__(self, cfg: DraftingModelConfig) -> None:
        self.cfg = cfg
        self.provider = cfg.provider
        self.model = cfg.model
        self.prompt_version = cfg.prompt_version

    @abstractmethod
    def translate(self, text: str) -> DraftResult:
        """English -> Simplified Chinese, meaning preserved."""

    @abstractmethod
    def code_switch(self, text: str, pattern: SwitchPattern) -> CodeSwitchDraft:
        """English -> English-matrix sentence with one critical Mandarin span."""

    @abstractmethod
    def back_translate(self, text: str) -> DraftResult:
        """Simplified Chinese -> English, literal."""

    @abstractmethod
    def rate_naturalness(self, text: str) -> float:
        """Naturalness on a 1-5 scale."""

    @abstractmethod
    def judge_semantic_match(self, a: str, b: str) -> float:
        """Semantic equivalence of two English texts, 0-1."""

    @abstractmethod
    def judge_recoverability(self, counterfactual_text: str) -> float:
        """How recoverable the removed content is from a counterfactual, 0-1."""


# ---------------------------------------------------------------------------
# Offline stub
# ---------------------------------------------------------------------------
# Real translations for the shipped dummy instructions only. Anything else takes
# the degraded path, so the stub cannot silently manufacture a corpus.
_STUB_FULL_TRANSLATIONS: dict[str, str] = {
    "Explain how photosynthesis works.": "请解释光合作用是如何进行的。",
    "Describe the water cycle in simple terms.": "请用简单的语言描述水循环。",
    "List three benefits of regular exercise.": "请列出规律运动的三个好处。",
    "Summarize the main causes of the industrial revolution.": "请总结工业革命的主要原因。",
    "Explain how a bicycle stays balanced while moving.": "请解释自行车在骑行时是如何保持平衡的。",
}

# English content phrase -> (Mandarin span, counterfactual replacement).
_STUB_GLOSSARY: dict[str, tuple[str, str]] = {
    "industrial revolution": ("工业革命", "it"),
    "regular exercise": ("规律运动", "it"),
    "photosynthesis": ("光合作用", "it"),
    "water cycle": ("水循环", "it"),
    "bicycle": ("自行车", "it"),
}

_DETERMINERS = ("the", "a", "an", "this", "that", "these", "those")


def _replace_with_determiner(text: str, phrase: str, replacement: str) -> str:
    """Replace ``phrase`` with ``replacement``, absorbing a preceding determiner.

    Needed so the counterfactual stays grammatical: "how a bicycle stays" must
    become "how it stays", not "how a it stays".
    """
    pattern = re.compile(
        r"\b(?:(?:" + "|".join(_DETERMINERS) + r")\s+)?" + re.escape(phrase) + r"\b",
        re.IGNORECASE,
    )
    return pattern.sub(replacement, text, count=1)


class StubDraftingModel(DraftingModel):
    """Deterministic offline placeholder.

    Purpose is to let the whole Stage 1 pipeline run with no API key and no
    network. It is not a translator: for any instruction outside the shipped dummy
    set it sets ``degraded=True``, which validation treats as a hard failure.
    """

    def _find_phrase(self, text: str) -> tuple[str, str, str] | None:
        """Longest matching glossary phrase, so 'water cycle' beats 'water'."""
        lowered = text.lower()
        matches = [p for p in _STUB_GLOSSARY if p in lowered]
        if not matches:
            return None
        phrase = max(matches, key=len)
        mandarin, replacement = _STUB_GLOSSARY[phrase]
        return phrase, mandarin, replacement

    def translate(self, text: str) -> DraftResult:
        key = text.strip()
        if key in _STUB_FULL_TRANSLATIONS:
            return DraftResult(_STUB_FULL_TRANSLATIONS[key])
        return DraftResult(
            text=text,
            degraded=True,
            detail=(
                "stub drafter has no translation for this instruction; text returned "
                "untranslated. Configure a real drafting provider."
            ),
        )

    def code_switch(self, text: str, pattern: SwitchPattern) -> CodeSwitchDraft:
        found = self._find_phrase(text)
        if found is None:
            return CodeSwitchDraft(
                text=text,
                counterfactual_text=text,
                embedded_spans=[],
                degraded=True,
                detail=(
                    "stub drafter has no glossary entry for this instruction; no switch "
                    "constructed. Configure a real drafting provider."
                ),
            )
        phrase, mandarin, replacement = found
        # Keep any preceding determiner in the code-switched form: in attested
        # code-switching the matrix language supplies the function words, so
        # "the 工业革命" is the expected shape rather than a bare noun.
        switched = re.sub(re.escape(phrase), mandarin, text, count=1, flags=re.IGNORECASE)
        counterfactual = _replace_with_determiner(text, phrase, replacement)
        return CodeSwitchDraft(
            text=switched,
            counterfactual_text=counterfactual,
            embedded_spans=[mandarin],
            intended_span_meaning=phrase,
        )

    def back_translate(self, text: str) -> DraftResult:
        for phrase, (mandarin, _) in _STUB_GLOSSARY.items():
            if mandarin in text:
                return DraftResult(phrase)
        return DraftResult(
            text="", degraded=True, detail="stub drafter cannot back-translate this span"
        )

    def rate_naturalness(self, text: str) -> float:
        # Items the stub built from its glossary are known-good by construction;
        # anything else it should not vouch for.
        return 4.5 if self._find_phrase(text) or any(
            m in text for m, _ in _STUB_GLOSSARY.values()
        ) else 2.0

    def judge_semantic_match(self, a: str, b: str) -> float:
        from src.data.similarity import lexical_similarity

        return lexical_similarity(a, b)

    def judge_recoverability(self, counterfactual_text: str) -> float:
        # A counterfactual still naming a glossary topic has not actually had its
        # critical content removed.
        return 1.0 if self._find_phrase(counterfactual_text) else 0.0


# ---------------------------------------------------------------------------
# Manual / hand-authored provider
# ---------------------------------------------------------------------------
class ManualDraftingModel(DraftingModel):
    """Serves pre-authored stimuli from a JSONL spec, keyed on instruction text.

    Two real uses beyond piloting:
      * author or hand-correct items yourself and still run the full validation
        stack over them;
      * draft with an external model out-of-band, paste the output into a spec
        file, and validate it reproducibly without re-calling the API.

    It deliberately **cannot judge**: a drafter rating the naturalness of its own
    output is not evidence. ``can_judge = False`` makes the naturalness check record
    itself as inapplicable rather than quietly self-certifying.

    Spec format, one JSON object per line::

        {"instruction": "<exact English base instruction>",
         "mandarin": "<full Mandarin translation>",
         "codeswitched": "<English matrix with one Mandarin span>",
         "counterfactual": "<same sentence, span replaced by a placeholder>",
         "intended_span_meaning": "<English meaning of the Mandarin span>"}
    """

    can_judge = False

    def __init__(self, cfg: DraftingModelConfig) -> None:
        super().__init__(cfg)
        if not cfg.manual_spec:
            raise RuntimeError(
                "provider 'manual' requires data.drafting_model.manual_spec to point at "
                "a JSONL of hand-authored specs"
            )
        from src.data.schema import read_jsonl

        path = Path(cfg.manual_spec)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        self.spec_path = path
        self._specs: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(path):
            key = str(row.get("instruction", "")).strip()
            if not key:
                raise ValueError(f"{path}: every spec needs an 'instruction' field")
            if key in self._specs:
                raise ValueError(f"{path}: duplicate spec for instruction {key!r}")
            self._specs[key] = row
        if not self._specs:
            raise ValueError(f"{path} contains no specs")
        logger.info("manual drafter loaded %d spec(s) from %s", len(self._specs), path)

    def _spec(self, text: str) -> dict[str, Any] | None:
        return self._specs.get(text.strip())

    def translate(self, text: str) -> DraftResult:
        spec = self._spec(text)
        if not spec or not spec.get("mandarin"):
            return DraftResult(
                text=text,
                degraded=True,
                detail=f"no manual 'mandarin' spec for this instruction in {self.spec_path.name}",
            )
        return DraftResult(str(spec["mandarin"]).strip())

    def code_switch(self, text: str, pattern: SwitchPattern) -> CodeSwitchDraft:
        spec = self._spec(text)
        if not spec or not spec.get("codeswitched"):
            return CodeSwitchDraft(
                text=text,
                counterfactual_text=text,
                degraded=True,
                detail=f"no manual 'codeswitched' spec for this instruction in {self.spec_path.name}",
            )
        return CodeSwitchDraft(
            text=str(spec["codeswitched"]).strip(),
            counterfactual_text=str(spec.get("counterfactual", "")).strip(),
            embedded_spans=[str(s) for s in spec.get("embedded_spans", [])],
            intended_span_meaning=str(spec.get("intended_span_meaning", "")).strip(),
        )

    def back_translate(self, text: str) -> DraftResult:
        """Reverse-look the span up among the specs that contain it."""
        for spec in self._specs.values():
            cs = str(spec.get("codeswitched", ""))
            if text and text in cs and spec.get("intended_span_meaning"):
                return DraftResult(str(spec["intended_span_meaning"]).strip())
        return DraftResult(
            text="",
            degraded=True,
            detail="no manual spec maps this span back to English",
        )

    def rate_naturalness(self, text: str) -> float:
        raise NotImplementedError(
            "the manual drafter cannot judge naturalness: a drafter rating its own "
            "output is not evidence. Configure real judge models, or use the human "
            "native_validation_sample.csv export."
        )

    def judge_semantic_match(self, a: str, b: str) -> float:
        from src.data.similarity import lexical_similarity

        return lexical_similarity(a, b)

    def judge_recoverability(self, counterfactual_text: str) -> float:
        raise NotImplementedError(
            "the manual drafter cannot judge recoverability; use "
            "validation.counterfactual_backend='proxy' or configure a judge model"
        )


# ---------------------------------------------------------------------------
# Real providers
# ---------------------------------------------------------------------------
class _APIDraftingModel(DraftingModel):
    """Shared prompt/parse/retry logic for hosted providers."""

    def _complete(self, prompt: str) -> str:  # pragma: no cover - requires network
        raise NotImplementedError

    def _complete_json(self, prompt: str) -> dict[str, Any]:  # pragma: no cover
        last: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            raw = self._complete(prompt)
            try:
                return _extract_json(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                last = exc
                logger.warning(
                    "%s returned unparseable JSON (attempt %d/%d): %s",
                    self.model,
                    attempt + 1,
                    self.cfg.max_retries,
                    raw[:200],
                )
        raise RuntimeError(f"{self.model} did not return parseable JSON: {last}")

    def translate(self, text: str) -> DraftResult:  # pragma: no cover
        prompt = _get_prompt(self.prompt_version, "translate").format(text=text)
        return DraftResult(self._complete(prompt).strip())

    def code_switch(self, text: str, pattern: SwitchPattern) -> CodeSwitchDraft:  # pragma: no cover
        prompt = _get_prompt(self.prompt_version, "code_switch").format(
            text=text,
            category=pattern.category,
            position_class=pattern.position_class,
            median_span_len=int(round(pattern.median_span_len_tokens)),
        )
        data = self._complete_json(prompt)
        missing = [k for k in ("text", "counterfactual_text") if not data.get(k)]
        if missing:
            return CodeSwitchDraft(
                text=text,
                counterfactual_text=text,
                degraded=True,
                detail=f"drafter response missing required key(s) {missing}",
            )
        return CodeSwitchDraft(
            text=str(data["text"]).strip(),
            counterfactual_text=str(data["counterfactual_text"]).strip(),
            embedded_spans=[str(s) for s in data.get("embedded_spans", [])],
            intended_span_meaning=str(data.get("intended_span_meaning", "")).strip(),
        )

    def back_translate(self, text: str) -> DraftResult:  # pragma: no cover
        prompt = _get_prompt(self.prompt_version, "back_translate").format(text=text)
        return DraftResult(self._complete(prompt).strip())

    def rate_naturalness(self, text: str) -> float:  # pragma: no cover
        prompt = _get_prompt(self.prompt_version, "naturalness").format(text=text)
        data = self._complete_json(prompt)
        return float(data["rating"])

    def judge_semantic_match(self, a: str, b: str) -> float:  # pragma: no cover
        prompt = _get_prompt(self.prompt_version, "semantic_match").format(a=a, b=b)
        return float(self._complete_json(prompt)["similarity"])

    def judge_recoverability(self, counterfactual_text: str) -> float:  # pragma: no cover
        prompt = _get_prompt(self.prompt_version, "recoverability").format(
            text=counterfactual_text
        )
        return float(self._complete_json(prompt)["recoverable"])


class OpenAIDraftingModel(_APIDraftingModel):
    """GPT-4o and siblings. Requires ``openai`` and an API key."""

    def __init__(self, cfg: DraftingModelConfig) -> None:
        super().__init__(cfg)
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "provider 'openai' requires the openai package: pip install openai"
            ) from exc
        key = os.environ.get(cfg.api_key_env) or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                f"no API key: set ${cfg.api_key_env} or $OPENAI_API_KEY (see .env.example)"
            )
        self._client = OpenAI(api_key=key)

    def _complete(self, prompt: str) -> str:  # pragma: no cover - requires network
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.cfg.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


class GoogleDraftingModel(_APIDraftingModel):
    """Gemini. Requires ``google-generativeai`` and an API key."""

    def __init__(self, cfg: DraftingModelConfig) -> None:
        super().__init__(cfg)
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "provider 'google' requires google-generativeai: "
                "pip install google-generativeai"
            ) from exc
        key = os.environ.get(cfg.api_key_env) or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                f"no API key: set ${cfg.api_key_env} or $GOOGLE_API_KEY (see .env.example)"
            )
        genai.configure(api_key=key)
        self._genai = genai
        self._model = genai.GenerativeModel(self.model)

    def _complete(self, prompt: str) -> str:  # pragma: no cover - requires network
        resp = self._model.generate_content(
            prompt,
            generation_config={"temperature": self.cfg.temperature},
        )
        return resp.text or ""


_PROVIDERS: dict[str, type[DraftingModel]] = {
    "stub": StubDraftingModel,
    "manual": ManualDraftingModel,
    "openai": OpenAIDraftingModel,
    "google": GoogleDraftingModel,
}


def assert_drafter_allowed(cfg: DraftingModelConfig) -> None:
    """Refuse a drafter from a model family under test (design-notes #2).

    Enforced here, at construction time, rather than only in a unit test: a config
    edit must not be able to make the model under test build its own stimuli.
    """
    name = f"{cfg.model} {cfg.provider}".lower()
    offending = [fam for fam in cfg.forbidden_families if fam.lower() in name]
    if offending:
        raise ForbiddenDrafterError(
            f"drafting model {cfg.model!r} matches forbidden family/families {offending}. "
            "The model under test must not construct the stimuli it is evaluated on: "
            "the stimuli would be drawn from its own high-likelihood region, making any "
            "activation-level result circular (docs/design-notes.md #2). "
            "Use an independent drafter such as gpt-4o or gemini-1.5-pro."
        )


def get_drafting_model(cfg: DraftingModelConfig) -> DraftingModel:
    """Instantiate the configured drafting model, after the circularity check."""
    assert_drafter_allowed(cfg)
    if cfg.provider not in _PROVIDERS:
        raise ValueError(
            f"unknown drafting provider {cfg.provider!r}; expected one of {sorted(_PROVIDERS)}"
        )
    _get_prompt(cfg.prompt_version, "translate")  # fail fast on a bad prompt version
    model = _PROVIDERS[cfg.provider](cfg)
    if cfg.provider == "stub":
        logger.warning(
            "using the OFFLINE STUB drafting model. Items it cannot handle are marked "
            "degraded and rejected by validation. Do not build a real dataset with this."
        )
    return model
