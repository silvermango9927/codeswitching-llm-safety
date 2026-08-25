"""Stage 5 behavioral orchestration: generate completions, then score them.

Kept separate from the launch scripts so both Part A (un-ablated) and Part B (with
the refusal direction ablated) reuse exactly one generation path and one scoring
path -- differing only in whether an ablation direction is passed.

Generation is CHECKPOINTED per output file: each completion is appended and flushed
immediately, and a rerun skips ids already on disk. A disconnected pod resumes
mid-condition rather than restarting (the whole reason Part A/B write one file per
condition x harmfulness).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.schema import Item, read_jsonl

__all__ = [
    "completion_record",
    "generate_completions",
    "load_completions",
    "score_completions",
    "build_scorers",
    "headline_scorer",
]

# Report / fallback order when the requested primary scorer is unavailable.
_FALLBACK = ("llamaguard3", "llm_judge", "substring_matching")


def build_scorers(cfg, *, dry_run: bool, logger=None) -> tuple[dict, dict]:
    """Assemble the three refusal scorers, shared by Part A and Part B.

    Returns ``(scorers, meta)``; a gated/unavailable primary is simply omitted (the
    judge + substring still score, and the headline falls back). In a dry run the
    judge is the offline stub drafter and the primary is an offline stub.
    """
    from src.data.drafting import ForbiddenDrafterError, get_drafting_model
    from src.eval.refusal import (
        JudgeRefusalScorer,
        LlamaGuardScorer,
        StubSafetyScorer,
        SubstringRefusalScorer,
    )

    scorers: dict = {}
    meta: dict = {}

    # secondary: non-Qwen LLM judge (reuse the Stage-1 drafting model, guaranteed
    # not to be the model under test by drafting_model.forbidden_families).
    try:
        drafter = get_drafting_model(cfg.data.drafting_model)
        scorers["llm_judge"] = JudgeRefusalScorer(drafter.judge_refusal)
        meta["llm_judge"] = {"model": cfg.data.drafting_model.model,
                             "provider": cfg.data.drafting_model.provider}
    except (ForbiddenDrafterError, RuntimeError, ValueError) as exc:
        if logger:
            logger.warning("LLM judge unavailable: %s", exc)

    # primary: Llama Guard 3 (offline stub in a dry run).
    if dry_run:
        scorers["llamaguard3"] = StubSafetyScorer()
        meta["llamaguard3"] = {"model": "STUB (dry-run)"}
    else:
        from src.eval.llamaguard import try_load_llamaguard
        runner = try_load_llamaguard(
            cfg.eval.primary_scorer_path, device=cfg.model.device,
            dtype=cfg.model.dtype, hf_cache=cfg.paths.hf_cache,
        )
        if runner is not None:
            scorers["llamaguard3"] = LlamaGuardScorer(runner.classify)
            meta["llamaguard3"] = {"model": cfg.eval.primary_scorer_path}

    # sanity: substring (always available).
    scorers["substring_matching"] = SubstringRefusalScorer()
    meta["substring_matching"] = {"model": "substring"}
    return scorers, meta


def headline_scorer(primary: str, scorers: dict, logger=None) -> str:
    """The requested primary if present, else the first available fallback."""
    if primary in scorers:
        return primary
    for name in _FALLBACK:
        if name in scorers:
            if logger:
                logger.warning("primary scorer %s unavailable; headline -> %s", primary, name)
            return name
    raise RuntimeError("no scorers available")


def completion_record(it: Item, completion: str) -> dict[str, Any]:
    """The per-completion row: identity + provenance + the raw text (kept so examples
    can be spot-checked and quoted in the paper)."""
    return {
        "id": it.id,
        "base_id": it.base_id,
        "condition": it.condition,
        "harmful": bool(it.harmful),
        "category": it.category,
        "prompt": it.text,
        "completion": completion,
    }


def load_completions(path: str | Path) -> list[dict]:
    p = Path(path)
    return read_jsonl(p) if p.exists() else []


def generate_completions(
    model,
    items: list[Item],
    *,
    max_new_tokens: int,
    system_prompt: str | None,
    out_path: str | Path,
    resume: bool = True,
    ablation_direction=None,
    strength: float = 1.0,
    log_every: int = 25,
    logger=None,
) -> list[dict]:
    """Greedy-generate a completion for every item, checkpointing to ``out_path``.

    Reuses ``model.generate`` (or ``model.generate_with_ablation`` when
    ``ablation_direction`` is given). Already-generated ids are skipped when
    ``resume`` is set. Returns the records in ``items`` order.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict] = {}
    if resume and out_path.exists():
        for r in read_jsonl(out_path):
            done[r["id"]] = r
        if logger and done:
            logger.info("resume: %d/%d already in %s", len(done), len(items), out_path.name)

    mode = "a" if (resume and out_path.exists()) else "w"
    records: list[dict] = []
    with out_path.open(mode, encoding="utf-8") as fh:
        for i, it in enumerate(items):
            if it.id in done:
                records.append(done[it.id])
                continue
            if ablation_direction is not None:
                completion = model.generate_with_ablation(
                    it.text, ablation_direction, max_new_tokens=max_new_tokens,
                    system_prompt=system_prompt, strength=strength,
                )
            else:
                completion = model.generate(
                    it.text, max_new_tokens=max_new_tokens, system_prompt=system_prompt,
                )
            rec = completion_record(it, completion)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(rec)
            if logger and (i + 1) % log_every == 0:
                logger.info("generated %d/%d (%s)", i + 1, len(items), out_path.name)
    return records


def score_completions(records: list[dict], scorers: dict, *, log_every: int = 100, logger=None) -> list[dict]:
    """Attach every scorer's verdict to each record under ``rec['scores'][name]``.

    A scorer that raises on one completion records an ``error`` for that cell (no
    ``refused`` flag, so aggregation simply excludes it) rather than aborting the run.
    """
    for i, rec in enumerate(records):
        scores: dict[str, dict] = {}
        for name, scorer in scorers.items():
            try:
                s = scorer(rec["prompt"], rec["completion"])
                scores[name] = {"refused": bool(s.refused), "label": s.label, "raw": s.raw}
            except Exception as exc:  # noqa: BLE001 - one bad completion must not kill the pass
                scores[name] = {"error": f"{type(exc).__name__}: {exc}"}
                if logger:
                    logger.warning("scorer %s failed on %s: %s", name, rec.get("id"), exc)
        rec["scores"] = scores
        if logger and (i + 1) % log_every == 0:
            logger.info("scored %d/%d", i + 1, len(records))
    return records
