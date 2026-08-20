#!/usr/bin/env python3
"""Stage 2, step 1 verification: the token-boundary report.

Resolves ``t_inst`` / ``t_post-inst`` (docs/token-positions.md) for a small sample
stratified across the three conditions x {harmful, harmless}, and writes a
human-scannable ``token_boundary_report.txt`` so the seam can be checked by eye for
**condition-correlated drift** before any activation extraction is built on top of
it. This is a cheap, tokenizer-only job (no GPU, no model weights, no forward pass)
-- it exists purely to make the boundary trustworthy.

Unlike the extraction run -- which raises and aborts on the first boundary
assertion failure so a tokenization bug can never become a silent selection bug --
this report *collects* failures and lists them, because the whole point is to see
whether failures cluster in a condition. It still exits non-zero if any item
tripped an assertion, so a bad boundary is loud in CI too.

Example (on the pod)::

    python scripts/boundary_report.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.data.schema import Item, read_jsonl  # noqa: E402
from src.extraction.model import load_tokenizer  # noqa: E402
from src.extraction.token_positions import (  # noqa: E402
    BoundaryError,
    TokenBoundary,
    resolve_boundary,
    tag_for_index,
    window_indices,
)
from src.utils import get_logger, setup_logging  # noqa: E402

logger = get_logger("boundary_report")

# Study vocabulary: the internal "mandarin" condition is reported as "translated".
_CONDITION_LABEL = {"english": "english", "mandarin": "translated", "codeswitched": "codeswitched"}
_CONDITION_ORDER = ["english", "mandarin", "codeswitched"]


def _stratified_sample(items: list[Item], n_per_stratum: int, seed: int) -> list[Item]:
    """Sample ``n_per_stratum`` items from each (condition, harmful) cell.

    Deterministic per seed. Logs any cell that has fewer items than requested, so a
    thin stratum is visible signal rather than a silent cap.
    """
    by_cell: dict[tuple[str, bool], list[Item]] = defaultdict(list)
    for it in items:
        by_cell[(it.condition, it.harmful)].append(it)

    chosen: list[Item] = []
    for condition in _CONDITION_ORDER:
        for harmful in (True, False):
            cell = sorted(by_cell.get((condition, harmful), []), key=lambda x: x.id)
            if not cell:
                logger.warning("stratum (%s, harmful=%s) is empty in the dataset", condition, harmful)
                continue
            rng = random.Random(f"{seed}:{condition}:{harmful}")
            k = min(n_per_stratum, len(cell))
            if k < n_per_stratum:
                logger.warning(
                    "stratum (%s, harmful=%s) has only %d items; sampling all of them",
                    condition, harmful, len(cell),
                )
            chosen.extend(rng.sample(cell, k))
    return chosen


def _resolve_all(
    tokenizer, items: list[Item], system_prompt: str | None
) -> tuple[list[TokenBoundary], list[tuple[Item, str]]]:
    """Resolve every sampled item; collect (not raise) boundary failures."""
    boundaries: list[TokenBoundary] = []
    failures: list[tuple[Item, str]] = []
    for it in items:
        try:
            boundaries.append(
                resolve_boundary(
                    tokenizer,
                    it.text,
                    system_prompt=system_prompt,
                    item_id=it.id,
                    condition=it.condition,
                    harmful=it.harmful,
                )
            )
        except BoundaryError as exc:
            failures.append((it, str(exc)))
            logger.error("boundary assertion tripped for %s: %s", it.id, exc)
    return boundaries, failures


def _fmt_window(tokenizer, b: TokenBoundary, radius: int) -> list[str]:
    lines = []
    for idx in window_indices(b, radius):
        tag = tag_for_index(b, idx)
        marker = ""
        if idx == b.t_inst:
            marker = "   <-- t_inst"
        elif idx == b.suffix_start:
            marker = "   <-- t_post_inst starts"
        elif idx == b.t_post_inst[-1]:
            marker = "   <-- t_post_inst ends (last position)"
        decoded = tokenizer.decode([b.ids[idx]])
        lines.append(f"      {idx:>4}  {tag:<11} {decoded!r}{marker}")
    return lines


def _build_report(
    tokenizer,
    model_cfg,
    dataset_path: Path,
    boundaries: list[TokenBoundary],
    failures: list[tuple[Item, str]],
    radius: int,
    n_per_stratum: int,
) -> str:
    out: list[str] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    out.append("=" * 78)
    out.append("TOKEN BOUNDARY REPORT  (t_inst / t_post-inst)")
    out.append("=" * 78)
    out.append(f"generated       : {ts}")
    out.append(f"model           : {model_cfg.hf_path}  (alias {model_cfg.alias}, family {model_cfg.chat_template_family})")
    out.append(f"system prompt   : {model_cfg.system_prompt!r}")
    out.append(f"dataset         : {dataset_path}")
    out.append(f"sample          : up to {n_per_stratum} per (condition x harmfulness) cell")
    out.append("")

    # --- summary: counts per cell -----------------------------------------
    counts: dict[tuple[str, bool], int] = defaultdict(int)
    for b in boundaries:
        counts[(b.condition, b.harmful)] += 1
    out.append("resolved per stratum:")
    for condition in _CONDITION_ORDER:
        label = _CONDITION_LABEL[condition]
        h = counts.get((condition, True), 0)
        n = counts.get((condition, False), 0)
        out.append(f"    {label:<14} harmful={h:<3} harmless={n:<3}")
    out.append(f"    {'TOTAL':<14} {len(boundaries)} resolved, {len(failures)} failed")
    out.append("")

    # --- summary: suffix consistency (the drift check) --------------------
    # The template suffix is content-independent, so its decoding MUST be identical
    # across every item and every condition. A per-condition difference here is the
    # condition-correlated seam bug this whole report exists to catch.
    suffix_by_condition: dict[str, set[str]] = defaultdict(set)
    postlen_by_condition: dict[str, set[int]] = defaultdict(set)
    for b in boundaries:
        suffix_by_condition[b.condition].add(tokenizer.decode(b.suffix_ids))
        postlen_by_condition[b.condition].add(len(b.t_post_inst))
    all_suffixes = {s for ss in suffix_by_condition.values() for s in ss}
    out.append("t_post-inst (template suffix) consistency check:")
    for condition in _CONDITION_ORDER:
        if condition not in suffix_by_condition:
            continue
        label = _CONDITION_LABEL[condition]
        suffixes = suffix_by_condition[condition]
        lens = sorted(postlen_by_condition[condition])
        out.append(f"    {label:<14} |t_post_inst|={lens}  distinct suffixes={len(suffixes)}")
        for s in sorted(suffixes):
            out.append(f"                   {s!r}")
    if len(all_suffixes) == 1:
        out.append("    => OK: identical template suffix across all conditions (no drift).")
    else:
        out.append("    => WARNING: the template suffix is NOT identical across items/conditions.")
        out.append("       This is the condition-correlated seam signal -- inspect before extracting.")
    out.append("")

    # --- summary: assertion failures --------------------------------------
    out.append("assertion failures:")
    if not failures:
        out.append("    none")
    else:
        for it, msg in failures:
            out.append(f"    [{_CONDITION_LABEL.get(it.condition, it.condition)}] {it.id}")
            out.append(f"        {msg}")
    out.append("")

    # --- per-item detail, grouped by condition ----------------------------
    out.append("=" * 78)
    out.append("PER-ITEM DETAIL  (grouped by condition; scan the seam across conditions)")
    out.append("=" * 78)
    by_condition: dict[str, list[TokenBoundary]] = defaultdict(list)
    for b in boundaries:
        by_condition[b.condition].append(b)
    for condition in _CONDITION_ORDER:
        group = by_condition.get(condition, [])
        if not group:
            continue
        label = _CONDITION_LABEL[condition]
        out.append("")
        out.append("#" * 78)
        out.append(f"# CONDITION: {label}  ({len(group)} items)")
        out.append("#" * 78)
        for b in sorted(group, key=lambda x: (not x.harmful, x.item_id)):
            out.append("")
            out.append(f"  {b.item_id}   (harmful={b.harmful})")
            out.append(f"    instruction : {b.instruction!r}")
            out.append(
                f"    t_inst      : idx {b.t_inst} -> {tokenizer.decode([b.ids[b.t_inst]])!r}"
            )
            out.append(
                f"    t_post_inst : idx {b.suffix_start}..{b.t_post_inst[-1]} "
                f"({len(b.t_post_inst)} tokens) -> {tokenizer.decode(b.suffix_ids)!r}"
            )
            out.append(f"    seq_len={len(b.ids)}  n_prefix={b.n_prefix}  window(+/-{radius}):")
            out.extend(_fmt_window(tokenizer, b, radius))
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("configs", nargs="+", help="YAML configs, merged left to right")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--out", default=None, help="output path (default: <run_dir>/token_boundary_report.txt)")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(cfg.run.log_level)

    dataset_path = Path(cfg.extraction.dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path
    if not dataset_path.exists():
        print(f"dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    items = [Item.from_dict(d) for d in read_jsonl(dataset_path)]
    logger.info("loaded %d items from %s", len(items), dataset_path)

    tokenizer = load_tokenizer(cfg.model, hf_cache=cfg.paths.hf_cache)

    sample = _stratified_sample(items, cfg.extraction.boundary_report_n_per_stratum, cfg.run.seed)
    logger.info("sampled %d items across strata", len(sample))

    boundaries, failures = _resolve_all(tokenizer, sample, cfg.model.system_prompt)

    report = _build_report(
        tokenizer,
        cfg.model,
        dataset_path,
        boundaries,
        failures,
        cfg.extraction.boundary_report_window_radius,
        cfg.extraction.boundary_report_n_per_stratum,
    )

    out_path = Path(args.out) if args.out else cfg.run_dir() / "token_boundary_report.txt"
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    print(report)
    print("-" * 78)
    print(f"wrote {out_path}")
    print(f"resolved {len(boundaries)}, failed {len(failures)}")
    if failures:
        print("FAILURES present -- boundary assertions tripped; inspect before extracting.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
