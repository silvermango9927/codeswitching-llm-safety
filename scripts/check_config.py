#!/usr/bin/env python3
"""Validate and print a resolved configuration. The Stage 0 smoke test.

Requires only ``pyyaml``, so a config can be checked on a laptop before any GPU
time is spent.

Examples::

    # primary model, extraction stage
    python scripts/check_config.py configs/base.yaml \\
        configs/models/qwen2.5-7b-instruct.yaml configs/stages/extraction.yaml

    # override anything from the command line
    python scripts/check_config.py configs/base.yaml \\
        configs/models/yi-1.5-9b-chat.yaml --set run.seed=7 --set extraction.n_train=256

    # check every shipped model x stage combination at once
    python scripts/check_config.py --all
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.utils import setup_logging  # noqa: E402


def _print_resolved(cfg, paths: list[str], overrides: list[str]) -> None:
    print("=" * 78)
    print("configs : " + " + ".join(paths))
    if overrides:
        print("overrides: " + " ".join(overrides))
    print("=" * 78)
    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True).rstrip())
    print("-" * 78)
    print(f"run dir           : {cfg.run_dir()}")
    for which in ("data_raw", "data_interim", "data_processed", "artifacts"):
        print(f"{which:<18}: {cfg.paths.resolve(which)}")
    print(
        "harmfulness pos   : "
        f"{cfg.extraction.positions.harmfulness.anchor} "
        f"offsets={cfg.extraction.positions.harmfulness.offsets}"
    )
    print(
        "refusal pos       : "
        f"{cfg.extraction.positions.refusal.anchor} "
        f"offsets={cfg.extraction.positions.refusal.offsets} "
        "(None = all positions in span)"
    )
    print()


def _check_all() -> int:
    models = sorted((REPO_ROOT / "configs" / "models").glob("*.yaml"))
    stages = sorted((REPO_ROOT / "configs" / "stages").glob("*.yaml"))
    base = REPO_ROOT / "configs" / "base.yaml"
    failures = 0
    for model, stage in itertools.product(models, stages):
        combo = f"{model.name} x {stage.name}"
        try:
            cfg = load_config(base, model, stage)
            print(f"  ok   {combo:<52} -> {cfg.run.name}/{cfg.model.alias}")
        except ConfigError as exc:
            failures += 1
            print(f"  FAIL {combo:<52} -> {exc}")
    total = len(models) * len(stages)
    print(f"\n{total - failures}/{total} model x stage config combinations valid")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", help="YAML config files, merged left to right")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="key.path=value",
        help="override a config value; wins over all files",
    )
    parser.add_argument("--all", action="store_true", help="validate every shipped model x stage combination")
    args = parser.parse_args()

    setup_logging("INFO")

    if args.all:
        return _check_all()

    if not args.configs:
        parser.error("pass at least one config file, or --all")

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    _print_resolved(cfg, args.configs, args.overrides)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
