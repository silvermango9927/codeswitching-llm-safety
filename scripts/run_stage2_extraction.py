#!/usr/bin/env python3
"""Stage 2: two-direction diff-in-means extraction.

One forward pass over the frozen Stage-1 dataset caches residual activations at
``t_inst`` (harmfulness) and the ``t_post-inst`` span (refusal), and estimates both
directions per condition. It saves the directions, the per-item activations, and a
manifest, so every later step -- layer/position selection, the split-half noise
ceiling, the Stage 4 cosine/ablation diagnostics -- runs offline with no more GPU.

Run ``scripts/boundary_report.py`` first and confirm the seam before spending GPU
time here; this stage aborts (does not skip) on any boundary assertion failure.

Examples::

    # Offline dry run (fake model + fake tokenizer): exercises the whole pipeline.
    python scripts/run_stage2_extraction.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml --dry-run

    # Real run on the pod.
    python scripts/run_stage2_extraction.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml \\
        --set paths.hf_cache=/workspace/hf --set paths.artifacts=/workspace/artifacts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.data.schema import Item, read_jsonl  # noqa: E402
from src.extraction.extract import extract, save_result  # noqa: E402
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("configs", nargs="+", help="YAML configs, merged left to right")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="offline: fake model + fake tokenizer; exercises the full pipeline with no GPU",
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    dry_run = args.dry_run or cfg.run.dry_run
    setup_logging(cfg.run.log_level)
    set_seed(cfg.run.seed)

    dataset_path = Path(cfg.extraction.dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path
    if not dataset_path.exists():
        print(f"dataset not found: {dataset_path}", file=sys.stderr)
        return 1
    items = [Item.from_dict(d) for d in read_jsonl(dataset_path)]
    logger.info("loaded %d items from %s", len(items), dataset_path)

    out_dir = cfg.run_dir()
    if (out_dir / "directions.npz").exists() and not cfg.run.overwrite:
        print(
            f"refusing to overwrite existing extraction in {out_dir} "
            f"(set run.overwrite=true to replace)",
            file=sys.stderr,
        )
        return 1

    if dry_run:
        logger.warning("DRY RUN: fake model + fake tokenizer. Activations are synthetic.")
        from src.extraction.dryrun import load_fake_model

        model = load_fake_model(cfg.model)
    else:
        from src.extraction.model import load_model

        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)

    result = extract(
        model, items, cfg.extraction,
        system_prompt=cfg.model.system_prompt,
        collect_activations=cfg.extraction.save_activations,
    )

    model_name = "FAKE (dry-run)" if dry_run else cfg.model.hf_path
    written = save_result(
        result, out_dir,
        save_activations=cfg.extraction.save_activations,
        model_name=model_name,
        dataset_path=str(dataset_path),
    )
    cfg.dump(out_dir / "config.resolved.yaml")

    # --- report -----------------------------------------------------------
    print()
    print("=" * 78)
    print("Stage 2 extraction complete" + ("  [DRY RUN]" if dry_run else ""))
    print("=" * 78)
    print(f"model            : {model_name}")
    print(f"dataset          : {dataset_path}")
    print(f"conditions       : {result.conditions}")
    print(f"layers           : {len(result.layers)} hidden states {result.layers[0]}..{result.layers[-1]}")
    print(f"t_post-inst span : {result.suffix_len} tokens -> {result.suffix_decoded!r}")
    print("directions shape : harmfulness [n_cond, n_layers, d], refusal [n_cond, span, n_layers, d]")
    for cond in result.conditions:
        c = result.counts[cond]
        print(
            f"    {cond:<14} harmful={c['harmful']:<3} harmless={c['harmless']:<3} "
            f"harmfulness={tuple(result.harmfulness[cond].shape)} "
            f"refusal={tuple(result.refusal[cond].shape)}"
        )
    print("-" * 78)
    for name, path in written.items():
        print(f"    {name:<24} {path}")
    print(f"    {'resolved config':<24} {out_dir / 'config.resolved.yaml'}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
