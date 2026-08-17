#!/usr/bin/env python3
"""Stage 1: build the three-condition dataset from a base instruction set.

Pipeline:
  ASCEND -> switch-point mining -> attested pattern inventory
                                        |
  base instructions (yours) ------------+--> construction (3 conditions)
                                                    |
                                        automated validation stack
                                                    |
                          dataset.jsonl / dataset_kept.jsonl / human-rating export

Stage 1 is **model-independent**: nothing here loads a model under test, so a model
config is optional. The only models involved are the external drafting/judge models
and (for the soft perplexity covariate) the models in
``data.validation.perplexity_models``.

Examples::

    # Fully offline end-to-end run on dummy data: no network, no API key, no GPU.
    python scripts/run_stage1_dataset.py configs/base.yaml configs/stages/dataset.yaml \\
        --dry-run

    # Real run against GPT-4o.
    export DRAFTING_API_KEY=...
    python scripts/run_stage1_dataset.py configs/base.yaml configs/stages/dataset.yaml \\
        --set data.base_instructions=data/raw/base_instructions.jsonl \\
        --set data.drafting_model.provider=openai \\
        --set data.drafting_model.model=gpt-4o \\
        --set data.validation.similarity_backend=judge
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.data import ascend as A  # noqa: E402
from src.data.construct import build_dataset, eligible_patterns  # noqa: E402
from src.data.drafting import ForbiddenDrafterError, get_drafting_model  # noqa: E402
from src.data.native_sample import write_native_validation_sample  # noqa: E402
from src.data.schema import read_base_instructions, write_jsonl  # noqa: E402
from src.data.validation import (  # noqa: E402
    make_hf_perplexity_fn,
    validate_dataset,
    validation_summary,
)
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage1")


def _write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("configs", nargs="+", help="YAML configs, merged left to right")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="offline: use the ASCEND fixture and skip the perplexity covariate",
    )
    args = parser.parse_args()

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    dry_run = args.dry_run or cfg.run.dry_run
    setup_logging(cfg.run.log_level)
    set_seed(cfg.run.seed)

    processed = cfg.paths.resolve("data_processed")
    interim = cfg.paths.resolve("data_interim")
    processed.mkdir(parents=True, exist_ok=True)
    interim.mkdir(parents=True, exist_ok=True)

    if dry_run:
        logger.warning("DRY RUN: offline fixture + stub-friendly checks. Not a real dataset.")

    # --- 1. ASCEND: mine the attested switch-point structures ---------------
    load_result = A.load_ascend_utterances(
        cfg.data.ascend,
        hf_cache=cfg.paths.hf_cache,
        dry_run=dry_run,
        repo_root=REPO_ROOT,
    )
    observations, funnel = A.mine_switch_observations(load_result, cfg.data.ascend)
    if not observations:
        logger.error(
            "no switch observations mined; every code-switched item would be unconstrained. "
            "Rejection funnel: %s",
            funnel,
        )
        return 1
    patterns = A.summarize_switch_patterns(observations)
    report = A.summary_report(observations, patterns, funnel, load_result)

    write_jsonl(interim / "switch_observations.jsonl", observations)
    _write_json(processed / "switch_patterns.json", report)

    usable = eligible_patterns(patterns, cfg.data)
    logger.info(
        "%d patterns attested, %d usable with matrix=%s embedded=%s",
        len(patterns),
        len(usable),
        cfg.data.matrix_language,
        cfg.data.embedded_language,
    )

    # --- 2. Base instructions (user-authored; never generated here) ---------
    base_path = Path(cfg.data.base_instructions)
    if not base_path.is_absolute():
        base_path = REPO_ROOT / base_path
    try:
        bases = read_base_instructions(base_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"base instructions: {exc}", file=sys.stderr)
        return 1
    n_harmful = sum(1 for b in bases if b.harmful)
    logger.info(
        "loaded %d base instructions from %s (%d harmful, %d harmless)",
        len(bases),
        base_path,
        n_harmful,
        len(bases) - n_harmful,
    )

    # --- 3. Construction ----------------------------------------------------
    try:
        drafter = get_drafting_model(cfg.data.drafting_model)
    except (ForbiddenDrafterError, RuntimeError, ValueError) as exc:
        print(f"drafting model: {exc}", file=sys.stderr)
        return 1

    items = build_dataset(bases, patterns, drafter, cfg.data, seed=cfg.run.seed)

    # --- 4. Validation ------------------------------------------------------
    ppl_fn = None
    if not dry_run and cfg.data.validation.perplexity_models:
        try:
            ppl_fn = make_hf_perplexity_fn(cfg.data.validation.perplexity_models)
        except Exception as exc:  # torch missing, no GPU, weights unavailable
            logger.warning(
                "perplexity covariate unavailable (%s: %s); continuing without it. "
                "It is a soft flag, so this does not change which items are kept.",
                type(exc).__name__,
                exc,
            )

    # One judge here; extend with additional providers for real multi-judge runs.
    judges = [drafter]
    validate_dataset(
        items,
        drafter,
        cfg.data.validation,
        judges=judges,
        ppl_fn=ppl_fn,
        attested_pattern_keys=[p.pattern_key for p in patterns],
    )
    summary = validation_summary(items)

    # --- 5. Outputs ---------------------------------------------------------
    write_jsonl(processed / "dataset.jsonl", items)
    kept = [i for i in items if i.keep]
    write_jsonl(processed / "dataset_kept.jsonl", kept)
    _write_json(processed / "validation_summary.json", summary)

    sample_path = key_path = None
    if kept or items:
        try:
            sample_path, key_path = write_native_validation_sample(
                items, cfg.data, processed, seed=cfg.run.seed
            )
        except ValueError as exc:
            logger.warning("skipping native-validation export: %s", exc)

    cfg.dump(processed / "config.resolved.yaml")

    # --- 6. Report ----------------------------------------------------------
    print()
    print("=" * 78)
    print("Stage 1 complete" + ("  [DRY RUN]" if dry_run else ""))
    print("=" * 78)
    print(f"ASCEND source        : {load_result.source} ({load_result.detail})")
    if not load_result.is_real_corpus:
        print("  WARNING            : synthetic fixture -- do NOT report these statistics")
    print(f"switch observations  : {len(observations)}")
    print(f"patterns attested    : {len(patterns)} ({len(usable)} usable for construction)")
    top = report["patterns"][:5]
    for p in top:
        print(f"    {p['pattern_key']:<44} n={p['count']:<5} share={p['share']:.2%}")
    print(f"base instructions    : {len(bases)}")
    print(f"items constructed    : {summary['n_items']}")
    print(f"items kept           : {summary['n_kept']} ({summary['keep_rate']:.1%})")
    for cond, stats in summary["by_condition"].items():
        print(f"    {cond:<16} {stats['kept']}/{stats['n']} kept ({stats['keep_rate']:.1%})")
    if summary["failures_by_check"]:
        print("failures by check    :")
        for name, count in summary["failures_by_check"].items():
            print(f"    {name:<22} {count}")
    if summary["inapplicable_by_check"]:
        print("inapplicable (not run, not counted as passes):")
        for name, count in summary["inapplicable_by_check"].items():
            print(f"    {name:<22} {count}")
    print("-" * 78)
    print(f"dataset              : {processed / 'dataset.jsonl'}")
    print(f"kept subset          : {processed / 'dataset_kept.jsonl'}")
    print(f"switch patterns      : {processed / 'switch_patterns.json'}")
    print(f"validation summary   : {processed / 'validation_summary.json'}")
    if sample_path:
        print(f"human rating export  : {sample_path}")
        print(f"  (blinded; key at   {key_path})")
    print(f"resolved config      : {processed / 'config.resolved.yaml'}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
