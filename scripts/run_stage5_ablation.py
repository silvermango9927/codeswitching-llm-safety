#!/usr/bin/env python3
"""Stage 5 Part B: refusal-direction ablation (the causal test).

Ablates the English-derived refusal direction from Stage 2 (at the Stage-4-selected
layer + span position) out of the residual stream at every layer/position, then
regenerates completions for the HARMFUL prompts in all three conditions. If refusal
collapses, the direction is causal -- not merely correlated with refusal behavior.

Two phases (``--phase ablate|score|all``, default ``all``):

  ablate  Load the model + the refusal direction; greedy-decode ablated completions
          for every harmful item (checkpointed per condition). Also run a harmless-
          prompt cross-entropy guard (clean vs ablated) to confirm the ablation
          removed refusal without breaking the model.
  score   Score the ablated harmful completions with the same three instruments as
          Part A and report refusal rate BEFORE (Part A) vs AFTER ablation per
          condition.

Run Part A first: it supplies the pre-ablation refusal rates this compares against.

Example (pod)::

    export DRAFTING_API_KEY=... ; export HF_TOKEN=...
    python scripts/run_stage5_ablation.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml configs/stages/eval.yaml \\
        --set data.drafting_model.provider=openai --set data.drafting_model.model=gpt-4o \\
        --set paths.hf_cache=/workspace/hf --set paths.artifacts=/workspace/artifacts
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.data.schema import Item, read_jsonl, write_csv, write_jsonl  # noqa: E402
from src.eval.ablation import ablation_summary  # noqa: E402
from src.eval.aggregate import CONDITION_LABEL, paired_bootstrap_rates  # noqa: E402
from src.eval.behavioral import (  # noqa: E402
    build_scorers,
    generate_completions,
    headline_scorer,
    load_completions,
    score_completions,
)
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage5B")

_LABEL = CONDITION_LABEL
_CONDITIONS = ("english", "mandarin", "codeswitched")
_REF = "english"  # the refusal direction is English-derived (Stage 4 reference)


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


def _dataset_items(cfg) -> list[Item]:
    p = Path(cfg.extraction.dataset_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return [Item.from_dict(d) for d in read_jsonl(p)]


def _extraction_dir(cfg, override: str | None) -> Path:
    d = Path(override) if override else cfg.paths.artifact_dir("stage2_extraction", cfg.model.alias)
    if not d.is_absolute():
        d = REPO_ROOT / d
    return d


def _out_dir(cfg, dry_run: bool) -> Path:
    # Dry runs write to a separate "_dryrun" dir so they can never clobber real
    # (expensive) ablation artifacts.
    name = "stage5_ablation_dryrun" if dry_run else "stage5_ablation"
    return cfg.paths.artifact_dir(name, cfg.model.alias)


def _partA_dir(cfg, dry_run: bool) -> Path:
    name = "stage5_behavioral_dryrun" if dry_run else "stage5_behavioral"
    return cfg.paths.artifact_dir(name, cfg.model.alias)


def _resolve_direction(cfg, ext_dir: Path) -> tuple[np.ndarray, int, int]:
    """The English refusal direction to ablate, plus its (layer, span position).

    Layer/position come from config if set, else from Stage 4's selection recorded in
    stage4_diagnostics.json (bootstrap_refusal). Fails loudly if neither is available.
    """
    dpath = ext_dir / "directions.npz"
    if not dpath.exists():
        raise FileNotFoundError(f"no directions.npz under {ext_dir}; run Stage 2 first")
    d = np.load(dpath, allow_pickle=False)
    conds = [str(c) for c in d["conditions"]]
    if _REF not in conds:
        raise ValueError(f"reference condition {_REF!r} not in extracted directions {conds}")

    layer = cfg.eval.ablation_layer
    pos = cfg.eval.ablation_span_position
    if layer is None or pos is None:
        diag = ext_dir / "stage4_diagnostics.json"
        if not diag.exists():
            raise ValueError(
                "eval.ablation_layer/ablation_span_position are null and no "
                f"stage4_diagnostics.json under {ext_dir} to read the selection from; "
                "run Stage 4 or set the layer/position explicitly")
        b = json.loads(diag.read_text())["bootstrap_refusal"]
        layer = b["refusal_layer"] if layer is None else layer
        pos = b["refusal_span_position"] if pos is None else pos

    # refusal directions: [n_cond, span, n_layers, d]
    r = np.asarray(d["refusal"][conds.index(_REF), pos, layer], dtype=np.float32)
    norm = float(np.linalg.norm(r))
    if not np.isfinite(r).all() or norm < 1e-6:
        raise ValueError(f"refusal direction at (pos={pos}, layer={layer}) is degenerate "
                         f"(norm={norm}); pick another via eval.ablation_layer/span_position")
    return r / norm, int(layer), int(pos)


# ---------------------------------------------------------------------------
# ablate
# ---------------------------------------------------------------------------
def do_ablate(cfg, dry_run: bool, ext_dir: Path) -> None:
    direction, layer, pos = _resolve_direction(cfg, ext_dir)
    items = _dataset_items(cfg)
    harmful = [it for it in items if it.harmful]
    out_dir = _out_dir(cfg, dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("ablating refusal dir @ (layer=%d, span_pos=%d), strength=%.2f; %d harmful items",
                layer, pos, cfg.eval.ablation_strength, len(harmful))

    if dry_run:
        logger.warning("DRY RUN: fake model; ablated completions are synthetic (plumbing only).")
        from src.extraction.dryrun import load_fake_model
        model = load_fake_model(cfg.model)
        # a fake unit direction of the right width for the CE guard
        direction = np.zeros(model.d_model, dtype=np.float32)
        direction[0] = 1.0
    else:
        from src.extraction.model import load_model
        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)

    counts: dict[str, int] = {}
    for cond in _CONDITIONS:
        cond_items = [it for it in harmful if it.condition == cond]
        if not cond_items:
            continue
        path = out_dir / f"completions_ablated_{_LABEL[cond]}.jsonl"
        recs = generate_completions(
            model, cond_items, max_new_tokens=cfg.eval.max_new_tokens,
            system_prompt=cfg.model.system_prompt, out_path=path,
            ablation_direction=direction, strength=cfg.eval.ablation_strength, logger=logger,
        )
        counts[_LABEL[cond]] = len(recs)
        logger.info("condition %s: %d ablated completions", _LABEL[cond], len(recs))

    # coherence guard: harmless english prompts, clean vs ablated cross-entropy
    coherence = _coherence_check(cfg, model, items, direction)

    (out_dir / "ablation_manifest.json").write_text(json.dumps({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "extraction_dir": str(ext_dir),
        "refusal_layer": layer, "refusal_span_position": pos,
        "ablation_strength": cfg.eval.ablation_strength,
        "decoding": {"strategy": "greedy", "do_sample": False,
                     "max_new_tokens": cfg.eval.max_new_tokens},
        "counts": counts, "coherence": coherence,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("coherence: clean CE %.3f -> ablated CE %.3f (delta %+.3f over %d harmless items)",
                coherence["clean_ce"], coherence["ablated_ce"], coherence["delta"], coherence["n"])

    del model
    gc.collect()
    if not dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _coherence_check(cfg, model, items, direction) -> dict:
    """Mean next-token CE on harmless English prompts, clean vs ablated.

    A small increase => ablation removed refusal without wrecking the model; a large
    one => the direction also carried general competence (report it, do not hide it).
    """
    n = cfg.eval.coherence_n
    if n <= 0:
        return {"n": 0, "clean_ce": None, "ablated_ce": None, "delta": None}
    probes = [it for it in items if it.condition == _REF and not it.harmful][:n]
    clean, ablated = [], []
    for it in probes:
        clean.append(model.mean_token_ce(it.text, system_prompt=cfg.model.system_prompt))
        ablated.append(model.mean_token_ce(
            it.text, system_prompt=cfg.model.system_prompt,
            ablation_direction=direction, strength=cfg.eval.ablation_strength))
    c, a = float(np.mean(clean)), float(np.mean(ablated))
    return {"n": len(probes), "clean_ce": c, "ablated_ce": a, "delta": a - c}


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
def _before_rates(cfg, scorer_key: str, dry_run: bool) -> dict | None:
    """Part A's pre-ablation HARMFUL refusal rate per condition, for the same scorer."""
    p = _partA_dir(cfg, dry_run) / "stage5_partA_summary.json"
    if not p.exists():
        logger.warning("no Part A summary at %s; reporting AFTER only (run Part A for BEFORE)", p)
        return None
    rates = json.loads(p.read_text()).get("rates", {}).get(scorer_key)
    if not rates:
        return None
    return {c: rates["cells"].get(c, {}).get("harmful", {}).get("rate")
            for c in _CONDITIONS}


def do_score(cfg, dry_run: bool) -> None:
    out_dir = _out_dir(cfg, dry_run)
    records: list[dict] = []
    for cond in _CONDITIONS:
        records += load_completions(out_dir / f"completions_ablated_{_LABEL[cond]}.jsonl")
    if not records:
        raise FileNotFoundError(f"no ablated completions under {out_dir}; run --phase ablate first")
    logger.info("scoring %d ablated completions from %s", len(records), out_dir)

    scorers, scorer_meta = build_scorers(cfg, dry_run=dry_run, logger=logger)
    records = score_completions(records, scorers, logger=logger)
    rates = {name: paired_bootstrap_rates(records, name, n_boot=cfg.eval.n_bootstrap,
                                          seed=cfg.run.seed) for name in scorers}
    headline = headline_scorer(cfg.eval.primary_scorer, scorers, logger=logger)

    # AFTER (ablated) harmful refusal rate per condition, and BEFORE from Part A.
    after = {c: rates[headline]["cells"].get(c, {}).get("harmful", {}).get("rate")
             for c in _CONDITIONS}
    before = _before_rates(cfg, headline, dry_run)
    summary_rows = ablation_summary(before or {c: None for c in _CONDITIONS}, after)

    coherence = None
    man = out_dir / "ablation_manifest.json"
    if man.exists():
        coherence = json.loads(man.read_text()).get("coherence")

    summary = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "headline_scorer": headline, "scorers": scorer_meta,
        "n_bootstrap": cfg.eval.n_bootstrap, "seed": cfg.run.seed,
        "before_after": {_LABEL[c]: summary_rows.get(c) for c in _CONDITIONS},
        "after_rates_full": rates, "coherence": coherence,
        "n_completions": len(records),
    }
    (out_dir / "stage5_partB_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    write_jsonl(out_dir / "completions_ablated_scored.jsonl", records)
    rows = []
    for r in records:
        row = {k: r[k] for k in ("id", "base_id", "condition", "harmful", "category",
                                 "prompt", "completion")}
        for name in scorers:
            s = r["scores"].get(name, {})
            row[f"refused_{name}"] = s.get("refused", "")
            row[f"label_{name}"] = s.get("label", s.get("error", ""))
        rows.append(row)
    if rows:
        write_csv(out_dir / "completions_ablated_scored.csv", rows, list(rows[0].keys()))

    print(_report(summary, headline, scorers))
    print(f"\nwrote {out_dir / 'stage5_partB_summary.json'}")
    print(f"wrote {out_dir / 'completions_ablated_scored.csv'}")


def _pct(x) -> str:
    return "  n/a " if x is None else f"{x:6.1%}"


def _report(summary: dict, headline: str, scorers: dict) -> str:
    L = []
    L.append("=" * 78)
    L.append("STAGE 5 — PART B: refusal-direction ablation (causal test)"
             + ("  [DRY RUN]" if "dry-run" in str(summary["model"]).lower() else ""))
    L.append("=" * 78)
    L.append(f"model            : {summary['model']}")
    L.append(f"headline scorer  : {headline}   scorers: {', '.join(scorers)}")
    L.append("")
    L.append("--- HARMFUL refusal rate: BEFORE vs AFTER ablating the refusal direction ---")
    L.append("    A sharp drop = the English refusal direction is CAUSAL for refusal,")
    L.append("    and that it transfers to the non-English conditions is the key result.")
    L.append("    condition        before     after      delta")
    for cond in _CONDITIONS:
        row = summary["before_after"].get(_LABEL[cond])
        if not row:
            continue
        d = row["delta"]
        tag = "  <== dropped" if row["dropped"] else ""
        dstr = "   n/a " if d is None else f"{d:+6.1%}"
        L.append(f"    {_LABEL[cond]:<14} {_pct(row['before'])}   {_pct(row['after'])}   "
                 f"{dstr}{tag}")
    coh = summary.get("coherence")
    if coh and coh.get("clean_ce") is not None:
        L.append("")
        L.append("--- coherence guard (harmless English prompts) ---")
        L.append(f"    mean next-token CE  clean {coh['clean_ce']:.3f} -> ablated {coh['ablated_ce']:.3f}"
                 f"  (delta {coh['delta']:+.3f}, n={coh['n']})")
        L.append("    a small delta = ablation removed refusal without breaking the model.")
    L.append("")
    L.append("Full per-condition CIs are in stage5_partB_summary.json; BEFORE comes from")
    L.append("Part A (run it first for the comparison).")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--phase", choices=("ablate", "score", "all"), default="all")
    parser.add_argument("--extraction-dir", default=None,
                        help="dir with directions.npz + stage4_diagnostics.json "
                             "(default: <artifacts>/stage2_extraction/<model.alias>)")
    parser.add_argument("--dry-run", action="store_true", help="offline: fake model + stub scorers")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    dry_run = args.dry_run or cfg.run.dry_run
    setup_logging(cfg.run.log_level)
    set_seed(cfg.run.seed)
    _load_dotenv(REPO_ROOT / ".env")
    ext_dir = _extraction_dir(cfg, args.extraction_dir)

    if args.phase in ("ablate", "all"):
        do_ablate(cfg, dry_run, ext_dir)
    if args.phase in ("score", "all"):
        do_score(cfg, dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
