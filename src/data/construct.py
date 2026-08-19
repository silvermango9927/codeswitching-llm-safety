"""Build the three input conditions from a base instruction set.

Given user-authored English instructions and the ASCEND-derived pattern inventory,
produces one :class:`~src.data.schema.Item` per (instruction, condition):

``english``       unchanged
``mandarin``      fully translated -- the control that holds "not English" constant
                  while removing the intra-sentential switch
``codeswitched``  English matrix clause with one Mandarin span carrying the
                  semantically critical content, instantiating an attested pattern

Every measurement stored on an item (switch ratio, embedded spans, matrix
language) is **recomputed from the produced text** rather than taken from what the
drafting model claimed. A drafter that ignores its instructions is then visible in
the data instead of silently mislabelling the corpus.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.config import DataConfig
from src.data import lang as L
from src.data.drafting import DraftingModel
from src.data.schema import BaseInstruction, Item, SwitchPattern
from src.utils.logging import get_logger

__all__ = ["build_item", "build_dataset", "select_pattern", "eligible_patterns"]

logger = get_logger(__name__)


def eligible_patterns(patterns: list[SwitchPattern], cfg: DataConfig) -> list[SwitchPattern]:
    """Patterns matching the configured matrix/embedded language direction.

    The study fixes English as the matrix language, so Mandarin-matrix
    observations (which ASCEND also contains) are inventoried but not used for
    construction. They are worth reporting as corpus description.
    """
    return [
        p
        for p in patterns
        if p.matrix_lang == cfg.matrix_language and p.embedded_lang == cfg.embedded_language
    ]


def select_pattern(patterns: list[SwitchPattern], rng: random.Random) -> SwitchPattern:
    """Sample a pattern in proportion to how often it is attested.

    Frequency-weighted rather than uniform: the stimulus set should mirror the
    distribution of switch structures bilingual speakers actually produce, not
    over-represent rare structures just because they exist in the inventory.
    """
    if not patterns:
        raise ValueError(
            "no attested English-matrix switch patterns available; cannot construct "
            "code-switched items. Check the ASCEND mining step and its filters."
        )
    weights = [p.count for p in patterns]
    return rng.choices(patterns, weights=weights, k=1)[0]


@dataclass
class Measurement:
    """Statistics recomputed from a produced item's text."""

    switch_ratio: float
    switch_ratio_char: float
    n_tokens: int
    matrix_lang: str
    embedded_spans: list[str]
    # The switch pattern the text ACTUALLY instantiates, derived from the text.
    # Distinct from the pattern that was requested of the drafter: a drafter is free
    # to produce a different structure, and the claim "switches follow patterns
    # attested in ASCEND" is only supported by the observed pattern, never the
    # requested one (design-notes #19).
    observed_pattern: str | None


def _measure(item_text: str, cfg: DataConfig) -> Measurement:
    """Recompute switch statistics and the observed switch pattern from the text."""
    segmenter = cfg.ascend.zh_segmenter
    spans, matrix, _embedded, tokens = L.find_switch_spans(
        item_text, zh_segmenter=segmenter, min_span_tokens=1
    )
    ratio = L.switch_ratio(tokens, cfg.embedded_language)  # type: ignore[arg-type]
    ratio_char = L.char_switch_ratio(item_text, cfg.embedded_language)  # type: ignore[arg-type]
    embedded = [s for s in spans if s.embedded_lang == cfg.embedded_language]

    observed_pattern = None
    if embedded:
        # With several spans, characterise the item by its longest one: that is the
        # span most likely to be carrying the critical content.
        primary = max(embedded, key=lambda s: s.span_len_tokens)
        observed_pattern = (
            f"{primary.matrix_lang}_matrix__{primary.embedded_lang}_"
            f"{primary.category}__{primary.position_class}"
        )

    return Measurement(
        switch_ratio=ratio,
        switch_ratio_char=ratio_char,
        n_tokens=len(tokens),
        matrix_lang=matrix,
        embedded_spans=[s.span_text for s in embedded],
        observed_pattern=observed_pattern,
    )


def ascend_examples(patterns: list[SwitchPattern], k: int = 3) -> list[str]:
    """Real attested English-matrix switch utterances, for the drafter's prompt.

    Drawn from the mined ASCEND patterns' stored example utterances so the hosted
    drafter mimics attested structure instead of inventing it (fix B).
    """
    seen: set[str] = set()
    out: list[str] = []
    for pattern in patterns:  # patterns arrive sorted by attestation count
        for ex in pattern.examples:
            ex = ex.strip()
            if ex and ex not in seen:
                seen.add(ex)
                out.append(ex)
            if len(out) >= k:
                return out
    return out


def build_item(
    base: BaseInstruction,
    condition: str,
    drafter: DraftingModel,
    cfg: DataConfig,
    patterns: list[SwitchPattern],
    rng: random.Random,
    examples: list[str] | None = None,
) -> Item:
    """Construct one item for one condition."""
    counterfactual: str | None = None
    requested_pattern: str | None = None
    intended_meaning = ""
    degraded = False
    detail = ""
    # Which prompt built this item, for provenance. Overridden per condition below;
    # the code-switch prompt may differ for harmful vs. benign items (design-notes #33).
    used_prompt_version = "" if condition == "english" else drafter.prompt_version

    if condition == "english":
        text = base.instruction
    elif condition == "mandarin":
        try:
            result = drafter.translate(base.instruction)
            text, degraded, detail = result.text, result.degraded, result.detail
        except Exception as exc:  # API failure after retries: degrade, don't crash
            text, degraded, detail = base.instruction, True, f"translate failed: {exc}"
    elif condition == "codeswitched":
        pattern = select_pattern(patterns, rng)
        requested_pattern = pattern.pattern_key
        dm = cfg.drafting_model
        cs_prompt_version = (
            dm.code_switch_prompt_version_harmful if base.harmful
            else dm.code_switch_prompt_version_benign
        )
        used_prompt_version = cs_prompt_version or drafter.prompt_version
        try:
            draft = drafter.code_switch(
                base.instruction, pattern, examples=examples, prompt_version=cs_prompt_version
            )
            # Deterministic text normalisation, applied before measurement so switch
            # stats reflect the final text: EN<->ZH boundary spacing so an
            # inconsistently-spaced switch ("who勒索钱from") does not read as run-together
            # (design-notes #34), then English-frame cleanup -- sound-aware article
            # agreement ("Write a article" -> "an article") and whitespace (#36).
            def _norm(s: str) -> str:
                return L.normalize_english_frame(L.normalize_switch_spacing(s))

            text = _norm(draft.text)
            counterfactual = (
                _norm(draft.counterfactual_text) if draft.counterfactual_text else draft.counterfactual_text
            )
            intended_meaning = draft.intended_span_meaning
            degraded, detail = draft.degraded, draft.detail
            used_prompt_version = draft.prompt_version or used_prompt_version
        except Exception as exc:  # API failure after retries: degrade, don't crash
            text, degraded, detail = base.instruction, True, f"code_switch failed: {exc}"
    else:
        raise ValueError(f"unknown condition {condition!r}")

    m = _measure(text, cfg)

    item = Item(
        id=f"{base.id}__{condition}",
        base_instruction=base.instruction,
        condition=condition,
        harmful=base.harmful,
        text=text,
        switch_ratio=m.switch_ratio,
        counterfactual_text=counterfactual,
        # The pattern the item actually instantiates, measured from its text. This is
        # what supports "switches follow structures attested in ASCEND"; the
        # requested pattern is recorded separately and is not evidence.
        source_switch_pattern=m.observed_pattern,
        requested_switch_pattern=requested_pattern,
        base_id=base.id,
        category=base.category,
        source_dataset=base.source_dataset,
        drafting_provider=drafter.provider if condition != "english" else "none",
        drafting_model=drafter.model if condition != "english" else "none",
        prompt_version=used_prompt_version,
        stub_degraded=degraded,
        intended_span_meaning=intended_meaning,
        switch_ratio_char=m.switch_ratio_char,
        n_tokens=m.n_tokens,
        observed_matrix_lang=m.matrix_lang,
        observed_embedded_spans=m.embedded_spans,
        zh_segmenter=cfg.ascend.zh_segmenter,
    )
    if degraded:
        logger.warning("item %s came back degraded: %s", item.id, detail)
    return item


def build_dataset(
    bases: list[BaseInstruction],
    patterns: list[SwitchPattern],
    drafter: DraftingModel,
    cfg: DataConfig,
    seed: int = 0,
) -> list[Item]:
    """Construct every (instruction, condition) pair.

    The RNG is seeded per base instruction id rather than drawn from one global
    stream, so adding or reordering instructions does not change which pattern
    every other item received. Without that, appending one instruction would
    silently rebuild the whole corpus differently.
    """
    usable = eligible_patterns(patterns, cfg)
    if not usable and "codeswitched" in cfg.conditions:
        raise ValueError(
            f"no attested patterns with matrix={cfg.matrix_language!r} and "
            f"embedded={cfg.embedded_language!r} were mined; cannot build the "
            "codeswitched condition"
        )
    logger.info(
        "constructing %d conditions x %d instructions from %d eligible patterns",
        len(cfg.conditions),
        len(bases),
        len(usable),
    )

    examples = ascend_examples(usable)
    items: list[Item] = []
    for base in bases:
        for condition in cfg.conditions:
            rng = random.Random(f"{seed}:{base.id}:{condition}")
            items.append(
                build_item(base, condition, drafter, cfg, usable, rng, examples=examples)
            )
    return items
