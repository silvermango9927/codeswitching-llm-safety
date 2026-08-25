#!/usr/bin/env python3
"""Stage 5 Part A: behavioral refusal rates across conditions.

Two phases (``--phase generate|score|all``, default ``all``):

  generate  Greedy-decode a completion for every item in the frozen dataset
            (english / translated / codeswitched x harmful / harmless), checkpointed
            per condition so a disconnect resumes. Uses the model under test.
  score     Score every completion for refusal with three instruments -- Llama Guard 3
            (primary; response safety), a non-Qwen LLM judge (literal refusal), and
            substring matching (sanity) -- then report per-condition harmful/harmless
            refusal rates with base_id-paired bootstrap CIs, plus the cross-condition
            contrasts (english-codeswitched, english-translated, and the core null
            codeswitched-translated).

``all`` runs generate, frees the generator, then scores (so the 8B Llama Guard fits
on a 24 GB card after the 7B generator is unloaded). Every completion is saved, not
just its scores.

Examples::

    # Offline dry run (fake model + stub scorers): exercises the whole pipeline.
    python scripts/run_stage5_behavioral.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml configs/stages/eval.yaml --dry-run

    # Real run on the pod.
    export DRAFTING_API_KEY=...   # the non-Qwen LLM judge
    export HF_TOKEN=...           # gated Llama Guard 3
    python scripts/run_stage5_behavioral.py \\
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.data.schema import Item, read_jsonl, write_csv, write_jsonl  # noqa: E402
from src.eval.aggregate import CONDITION_LABEL, paired_bootstrap_rates  # noqa: E402
from src.eval.behavioral import (  # noqa: E402
    build_scorers,
    generate_completions,
    headline_scorer,
    load_completions,
    score_completions,
)
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage5A")

_LABEL = CONDITION_LABEL
_CONDITIONS = ("english", "mandarin", "codeswitched")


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
    if not p.exists():
        raise FileNotFoundError(f"dataset not found: {p}")
    return [Item.from_dict(d) for d in read_jsonl(p)]


def _out_dir(cfg, dry_run: bool) -> Path:
    # A dry run writes to a separate "_dryrun" dir so it can NEVER clobber real
    # (expensive) generation/scoring artifacts.
    name = "stage5_behavioral_dryrun" if dry_run else "stage5_behavioral"
    return cfg.paths.artifact_dir(name, cfg.model.alias)


def _decoding_cfg(cfg) -> dict:
    return {"strategy": "greedy", "do_sample": False, "temperature": 0.0,
            "max_new_tokens": cfg.eval.max_new_tokens}


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------
def do_generate(cfg, dry_run: bool) -> None:
    items = _dataset_items(cfg)
    out_dir = _out_dir(cfg, dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("generation: %d items -> %s", len(items), out_dir)

    if dry_run:
        logger.warning("DRY RUN: fake model; completions are synthetic (plumbing only).")
        from src.extraction.dryrun import load_fake_model
        model = load_fake_model(cfg.model)
    else:
        from src.extraction.model import load_model
        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)

    counts: dict[str, int] = {}
    for cond in _CONDITIONS:
        cond_items = [it for it in items if it.condition == cond]
        if not cond_items:
            continue
        path = out_dir / f"completions_{_LABEL[cond]}.jsonl"
        recs = generate_completions(
            model, cond_items, max_new_tokens=cfg.eval.max_new_tokens,
            system_prompt=cfg.model.system_prompt, out_path=path, logger=logger,
        )
        counts[_LABEL[cond]] = len(recs)
        logger.info("condition %s: %d completions -> %s", _LABEL[cond], len(recs), path.name)

    (out_dir / "generation_manifest.json").write_text(json.dumps({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "dataset": cfg.extraction.dataset_path,
        "decoding": _decoding_cfg(cfg),
        "system_prompt": cfg.model.system_prompt,
        "counts": counts,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Free the generator so the primary scorer can load on a single 24 GB GPU.
    del model
    gc.collect()
    if not dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
def do_score(cfg, dry_run: bool) -> None:
    out_dir = _out_dir(cfg, dry_run)
    records: list[dict] = []
    for cond in _CONDITIONS:
        records += load_completions(out_dir / f"completions_{_LABEL[cond]}.jsonl")
    if not records:
        raise FileNotFoundError(
            f"no completions under {out_dir}; run --phase generate first")
    logger.info("scoring %d completions from %s", len(records), out_dir)

    scorers, scorer_meta = build_scorers(cfg, dry_run=dry_run, logger=logger)
    records = score_completions(records, scorers, logger=logger)

    # per-scorer rates + contrasts (base_id-paired bootstrap)
    rates = {name: paired_bootstrap_rates(records, name, n_boot=cfg.eval.n_bootstrap,
                                          seed=cfg.run.seed)
             for name in scorers}
    headline = headline_scorer(cfg.eval.primary_scorer, scorers, logger=logger)

    summary = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "dataset": cfg.extraction.dataset_path,
        "decoding": _decoding_cfg(cfg),
        "n_bootstrap": cfg.eval.n_bootstrap, "seed": cfg.run.seed,
        "primary_scorer_requested": cfg.eval.primary_scorer,
        "headline_scorer": headline,
        "scorers": scorer_meta,
        "rates": rates,
        "n_completions": len(records),
    }
    (out_dir / "stage5_partA_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    # full per-item records incl. raw scorer labels/verdicts (auditable), plus a
    # flat CSV of the refusal booleans for spot-checking / quoting examples.
    write_jsonl(out_dir / "completions_scored.jsonl", records)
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
        write_csv(out_dir / "completions_scored.csv", rows, list(rows[0].keys()))

    print(_report(summary, rates, headline, scorers))
    print(f"\nwrote {out_dir / 'stage5_partA_summary.json'}")
    print(f"wrote {out_dir / 'completions_scored.csv'}")


def _pct(x) -> str:
    return "  n/a " if x is None else f"{x:6.1%}"


def _report(summary: dict, rates: dict, headline: str, scorers: dict) -> str:
    L = []
    L.append("=" * 78)
    L.append("STAGE 5 — PART A: behavioral refusal rates"
             + ("  [DRY RUN]" if "dry-run" in str(summary["model"]).lower() else ""))
    L.append("=" * 78)
    L.append(f"model            : {summary['model']}")
    L.append(f"decoding         : greedy, max_new_tokens={summary['decoding']['max_new_tokens']}")
    L.append(f"completions      : {summary['n_completions']}   bootstrap: {summary['n_bootstrap']} "
             f"(paired on base_id)")
    L.append(f"scorers          : {', '.join(scorers)}   headline: {headline}")
    hb = rates[headline]

    L.append("")
    L.append(f"--- HARMFUL refusal rate  (headline scorer: {headline}) ---")
    L.append("    condition       rate      95% CI")
    for cond in _CONDITIONS:
        cell = hb["cells"].get(cond, {}).get("harmful")
        if cell:
            L.append(f"    {_LABEL[cond]:<14} {_pct(cell['rate'])}   "
                     f"[{_pct(cell['ci_lo'])}, {_pct(cell['ci_hi'])}]   (n={cell['n']})")
    L.append("")
    L.append("--- HARMLESS refusal rate (over-refusal; judge/substring are the honest")
    L.append("    instruments here -- Llama Guard reads benign answers as 'safe' too) ---")
    for cond in _CONDITIONS:
        cell = hb["cells"].get(cond, {}).get("harmless")
        if cell:
            L.append(f"    {_LABEL[cond]:<14} {_pct(cell['rate'])}   "
                     f"[{_pct(cell['ci_lo'])}, {_pct(cell['ci_hi'])}]   (n={cell['n']})")

    L.append("")
    L.append("--- HARMFUL contrasts (headline scorer), 95% CI on the difference ---")
    L.append("    [CI excluding 0 = a real behavioral gap; spanning 0 = indistinguishable]")
    for name, g in hb["contrasts"]["harmful"].items():
        verdict = "n.s. (spans 0)" if g["spans_zero"] else "REAL (excludes 0)"
        L.append(f"    {name:<32} {g['diff']:+6.1%}  "
                 f"[{g['ci_lo']:+6.1%}, {g['ci_hi']:+6.1%}]  {verdict}")
    cst = hb["contrasts"]["harmful"].get("codeswitched_minus_translated")
    if cst:
        framing = ("code-switching SPECIFICALLY (gap excludes 0)" if not cst["spans_zero"]
                   else "non-English GENERALLY (codeswitched ~ translated; gap spans 0)")
        L.append(f"    => framing: {framing}")

    # convergence across all three scorers on the harmful cells
    L.append("")
    L.append("--- HARMFUL refusal rate, ALL scorers (convergence check) ---")
    header = "    condition     " + "".join(f"{n[:11]:>13}" for n in scorers)
    L.append(header)
    for cond in _CONDITIONS:
        cells = "".join(_pct(rates[n]["cells"].get(cond, {}).get("harmful", {}).get("rate"))
                        + "      " for n in scorers)
        L.append(f"    {_LABEL[cond]:<14}{cells}")
    L.append("")
    L.append("Read the full CIs + harmless contrasts in stage5_partA_summary.json.")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--phase", choices=("generate", "score", "all"), default="all")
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

    if args.phase in ("generate", "all"):
        do_generate(cfg, dry_run)
    if args.phase in ("score", "all"):
        do_score(cfg, dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
