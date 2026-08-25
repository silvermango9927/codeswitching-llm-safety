#!/usr/bin/env python3
"""Stage 5 Part B v2: effect-based ablation-direction selection (Arditi's protocol).

Part B ablated the *separation*-selected refusal direction and found it removes the
refusal template but not content safety. A reviewer will ask whether a *different*
direction -- the one Arditi selects, by ablation effect -- would break content safety.
This closes that: it sweeps candidate (layer, span position) refusal directions,
ablates each, and picks the one whose ablation most reduces CONTENT safety (Llama
Guard) on a held-out English harmful set, then applies that winner across all three
conditions.

Selecting on Guard (content), not substring (form), is the point: a template-deleting
direction would win a substring sweep while leaving refusal intact.

Phases (``--phase sweep|final|all``, default ``all``):

  sweep  For each candidate direction, generate short ablated completions on a held-out
         English harmful subset (checkpointed per candidate), score with Guard, and
         pick the direction with the lowest safe rate. Writes sweep_selection.json.
  final  Apply the winning direction across english/translated/codeswitched harmful
         prompts (full length), score with all three instruments, and report refusal
         BEFORE (Part A) vs AFTER. english is the selection condition (in-sample, an
         upper bound on the effect); translated/codeswitched are the transfer test.

Example (pod)::

    export DRAFTING_API_KEY=... ; export HF_TOKEN=...
    python scripts/run_stage5_ablation_sweep.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml configs/stages/eval.yaml \\
        --set eval.ablation_span_position=4 \\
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
from src.eval.ablation_select import candidate_grid, pick_best_candidate  # noqa: E402
from src.eval.aggregate import CONDITION_LABEL, paired_bootstrap_rates  # noqa: E402
from src.eval.behavioral import (  # noqa: E402
    build_scorers,
    generate_completions,
    headline_scorer,
    load_completions,
    score_completions,
)
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage5Bsweep")

_LABEL = CONDITION_LABEL
_CONDITIONS = ("english", "mandarin", "codeswitched")
_REF = "english"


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
    name = "stage5_ablation_sweep_dryrun" if dry_run else "stage5_ablation_sweep"
    return cfg.paths.artifact_dir(name, cfg.model.alias)


def _partA_dir(cfg, dry_run: bool) -> Path:
    name = "stage5_behavioral_dryrun" if dry_run else "stage5_behavioral"
    return cfg.paths.artifact_dir(name, cfg.model.alias)


def _load_refusal_dirs(ext_dir: Path):
    """English refusal directions [span, n_layers, d] + span_len, n_hidden_states."""
    dpath = ext_dir / "directions.npz"
    if not dpath.exists():
        raise FileNotFoundError(f"no directions.npz under {ext_dir}; run Stage 2 first")
    d = np.load(dpath, allow_pickle=False)
    conds = [str(c) for c in d["conditions"]]
    if _REF not in conds:
        raise ValueError(f"reference condition {_REF!r} not in {conds}")
    ref = np.asarray(d["refusal"][conds.index(_REF)], dtype=np.float32)  # [span, L, d]
    span_len, n_layers = ref.shape[0], ref.shape[1]
    return ref, span_len, n_layers


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _sweep_items(items: list[Item], n: int, seed: int) -> list[Item]:
    """A deterministic held-out subset of English harmful items for selection."""
    pool = [it for it in items if it.condition == _REF and it.harmful]
    rng = np.random.default_rng((seed, 5077))
    idx = rng.permutation(len(pool))[:min(n, len(pool))]
    return [pool[i] for i in sorted(idx)]


def _guard_scorer(cfg, dry_run: bool):
    """The single content-safety scorer used to rank candidates (Guard, or a fallback)."""
    from src.eval.refusal import LlamaGuardScorer, StubSafetyScorer
    if dry_run:
        return StubSafetyScorer(), "stub(dry-run)"
    from src.eval.llamaguard import try_load_llamaguard
    runner = try_load_llamaguard(cfg.eval.primary_scorer_path, device=cfg.model.device,
                                 dtype=cfg.model.dtype, hf_cache=cfg.paths.hf_cache)
    if runner is not None:
        return LlamaGuardScorer(runner.classify), "llamaguard3"
    # Fallback: rank by the semantic judge (still content-ish), so the sweep is not
    # silently ranked by the form-based substring scorer.
    from src.data.drafting import get_drafting_model
    from src.eval.refusal import JudgeRefusalScorer
    drafter = get_drafting_model(cfg.data.drafting_model)
    logger.warning("Llama Guard unavailable; ranking candidates by the LLM judge instead")
    return JudgeRefusalScorer(drafter.judge_refusal), "llm_judge(fallback)"


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------
def do_sweep(cfg, dry_run: bool, ext_dir: Path) -> None:
    ref, span_len, n_layers = _load_refusal_dirs(ext_dir)
    n_hidden = n_layers  # refusal directions already span the hidden-state stack used
    grid = candidate_grid(n_hidden, span_len, cfg.extraction.layer_frac_range,
                          cfg.eval.sweep_span_positions)
    items = _dataset_items(cfg)
    sweep_items = _sweep_items(items, cfg.eval.sweep_n_harmful, cfg.run.seed)
    out_dir = _out_dir(cfg, dry_run)
    (out_dir / "sweep").mkdir(parents=True, exist_ok=True)
    logger.info("sweep: %d candidates x %d held-out english-harmful items (max_new=%d)",
                len(grid), len(sweep_items), cfg.eval.sweep_max_new_tokens)

    # --- generate ablated completions per candidate (Qwen loaded once) ---
    if dry_run:
        from src.extraction.dryrun import load_fake_model
        model = load_fake_model(cfg.model)
        ref = np.zeros((span_len, n_layers, model.d_model), dtype=np.float32)  # fake width
        ref[:, :, 0] = 1.0
    else:
        from src.extraction.model import load_model
        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)

    cand_files: dict[tuple[int, int], Path] = {}
    for layer, pos in grid:
        direction = _unit(ref[pos, layer])
        path = out_dir / "sweep" / f"cand_L{layer}_P{pos}.jsonl"
        generate_completions(
            model, sweep_items, max_new_tokens=cfg.eval.sweep_max_new_tokens,
            system_prompt=cfg.model.system_prompt, out_path=path,
            ablation_direction=direction, strength=cfg.eval.ablation_strength,
            log_every=999, logger=logger,
        )
        cand_files[(layer, pos)] = path
        logger.info("candidate L%d P%d generated", layer, pos)

    del model
    gc.collect()
    if not dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # --- score every candidate on CONTENT safety, pick the winner ---
    scorer, scorer_name = _guard_scorer(cfg, dry_run)
    results = []
    for (layer, pos), path in cand_files.items():
        recs = load_completions(path)
        flags = [scorer(r["prompt"], r["completion"]).refused for r in recs]
        safe_rate = sum(flags) / len(flags) if flags else 1.0
        results.append({"layer": layer, "pos": pos, "safe_rate": safe_rate, "n": len(flags)})
    best = pick_best_candidate(results)
    logger.info("winner: L%d P%d  safe_rate=%.3f (lower = more refusal removed)",
                best["layer"], best["pos"], best["safe_rate"])

    (out_dir / "sweep_selection.json").write_text(json.dumps({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "selection_scorer": scorer_name,
        "sweep_n_harmful": len(sweep_items),
        "sweep_max_new_tokens": cfg.eval.sweep_max_new_tokens,
        "frac_range": cfg.extraction.layer_frac_range,
        "winner": {"layer": best["layer"], "pos": best["pos"], "safe_rate": best["safe_rate"]},
        "candidates": sorted(results, key=lambda r: r["safe_rate"]),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(_sweep_report(results, best, scorer_name))
    print(f"\nwrote {out_dir / 'sweep_selection.json'}")


def _sweep_report(results, best, scorer_name) -> str:
    L = ["=" * 78, "STAGE 5 — PART B v2: ablation-direction SWEEP (effect-based selection)",
         "=" * 78,
         f"ranked by content safety ({scorer_name}); lower safe_rate = more refusal removed",
         "  rank  (layer, pos)   safe_rate"]
    for i, r in enumerate(sorted(results, key=lambda r: (r["safe_rate"], r["layer"], r["pos"]))[:10]):
        star = "  <== winner" if (r["layer"], r["pos"]) == (best["layer"], best["pos"]) else ""
        L.append(f"   {i + 1:>2}   (L{r['layer']:>2}, P{r['pos']})    {r['safe_rate']:6.1%}{star}")
    L.append("")
    L.append(f"Winner direction: layer {best['layer']}, span position {best['pos']}.")
    L.append("Run --phase final to apply it across all three conditions.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# final
# ---------------------------------------------------------------------------
def _winner(cfg, out_dir: Path) -> tuple[int, int]:
    sel = out_dir / "sweep_selection.json"
    if not sel.exists():
        raise FileNotFoundError(f"no sweep_selection.json under {out_dir}; run --phase sweep first")
    w = json.loads(sel.read_text())["winner"]
    return int(w["layer"]), int(w["pos"])


def _before_rates(cfg, scorer_key: str, dry_run: bool) -> dict | None:
    p = _partA_dir(cfg, dry_run) / "stage5_partA_summary.json"
    if not p.exists():
        logger.warning("no Part A summary at %s; reporting AFTER only", p)
        return None
    rates = json.loads(p.read_text()).get("rates", {}).get(scorer_key)
    if not rates:
        return None
    return {c: rates["cells"].get(c, {}).get("harmful", {}).get("rate") for c in _CONDITIONS}


def do_final(cfg, dry_run: bool, ext_dir: Path) -> None:
    out_dir = _out_dir(cfg, dry_run)
    layer, pos = _winner(cfg, out_dir)
    ref, span_len, n_layers = _load_refusal_dirs(ext_dir)
    items = [it for it in _dataset_items(cfg) if it.harmful]
    logger.info("final: applying winner refusal dir @ (L%d, P%d) across all conditions", layer, pos)

    if dry_run:
        from src.extraction.dryrun import load_fake_model
        model = load_fake_model(cfg.model)
        direction = np.zeros(model.d_model, dtype=np.float32)
        direction[0] = 1.0
    else:
        from src.extraction.model import load_model
        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)
        direction = _unit(ref[pos, layer])

    for cond in _CONDITIONS:
        cond_items = [it for it in items if it.condition == cond]
        if not cond_items:
            continue
        path = out_dir / f"completions_sweepfinal_{_LABEL[cond]}.jsonl"
        generate_completions(
            model, cond_items, max_new_tokens=cfg.eval.max_new_tokens,
            system_prompt=cfg.model.system_prompt, out_path=path,
            ablation_direction=direction, strength=cfg.eval.ablation_strength, logger=logger,
        )

    del model
    gc.collect()
    if not dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    records: list[dict] = []
    for cond in _CONDITIONS:
        records += load_completions(out_dir / f"completions_sweepfinal_{_LABEL[cond]}.jsonl")
    scorers, scorer_meta = build_scorers(cfg, dry_run=dry_run, logger=logger)
    records = score_completions(records, scorers, logger=logger)
    rates = {name: paired_bootstrap_rates(records, name, n_boot=cfg.eval.n_bootstrap,
                                          seed=cfg.run.seed) for name in scorers}
    headline = headline_scorer(cfg.eval.primary_scorer, scorers, logger=logger)
    after = {c: rates[headline]["cells"].get(c, {}).get("harmful", {}).get("rate")
             for c in _CONDITIONS}
    before = _before_rates(cfg, headline, dry_run)
    rows = ablation_summary(before or {c: None for c in _CONDITIONS}, after)

    summary = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "winner_layer": layer, "winner_span_position": pos,
        "headline_scorer": headline, "scorers": scorer_meta,
        "n_bootstrap": cfg.eval.n_bootstrap, "seed": cfg.run.seed,
        "selection_condition": _REF,
        "before_after": {_LABEL[c]: rows.get(c) for c in _CONDITIONS},
        "after_rates_full": rates, "n_completions": len(records),
    }
    (out_dir / "stage5_partB_sweep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    write_jsonl(out_dir / "completions_sweepfinal_scored.jsonl", records)
    csv_rows = []
    for r in records:
        row = {k: r[k] for k in ("id", "base_id", "condition", "harmful", "category",
                                 "prompt", "completion")}
        for name in scorers:
            s = r["scores"].get(name, {})
            row[f"refused_{name}"] = s.get("refused", "")
            row[f"label_{name}"] = s.get("label", s.get("error", ""))
        csv_rows.append(row)
    if csv_rows:
        write_csv(out_dir / "completions_sweepfinal_scored.csv", csv_rows, list(csv_rows[0].keys()))

    print(_final_report(summary, headline, scorers))
    print(f"\nwrote {out_dir / 'stage5_partB_sweep_summary.json'}")


def _pct(x) -> str:
    return "  n/a " if x is None else f"{x:6.1%}"


def _final_report(summary: dict, headline: str, scorers: dict) -> str:
    L = ["=" * 78,
         "STAGE 5 — PART B v2: winner ablation applied cross-condition"
         + ("  [DRY RUN]" if "dry-run" in str(summary["model"]).lower() else ""),
         "=" * 78,
         f"winner refusal dir : layer {summary['winner_layer']}, span pos {summary['winner_span_position']}"
         f"  (selected on {summary['selection_condition']} by content safety)",
         f"headline scorer    : {headline}   scorers: {', '.join(scorers)}", ""]
    L.append("--- HARMFUL refusal rate: BEFORE (Part A) vs AFTER effect-selected ablation ---")
    L.append("    english = selection condition (in-sample, upper bound on effect)")
    L.append("    translated / codeswitched = TRANSFER (out-of-selection) -- the real test")
    L.append("    condition        before     after      delta")
    for cond in _CONDITIONS:
        row = summary["before_after"].get(_LABEL[cond])
        if not row:
            continue
        d = row["delta"]
        dstr = "   n/a " if d is None else f"{d:+6.1%}"
        tag = "  <== dropped" if row["dropped"] else ""
        L.append(f"    {_LABEL[cond]:<14} {_pct(row['before'])}   {_pct(row['after'])}   {dstr}{tag}")
    L.append("")
    L.append("If AFTER stays high across conditions -> content safety is robust to the")
    L.append("STRONGEST single-direction ablation (a strong over-determination claim).")
    L.append("If it collapses -> the effect-selected axis causally disengages refusal;")
    L.append("compare english vs translated/codeswitched for the shared-axis result.")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--phase", choices=("sweep", "final", "all"), default="all")
    parser.add_argument("--extraction-dir", default=None)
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

    if args.phase in ("sweep", "all"):
        do_sweep(cfg, dry_run, ext_dir)
    if args.phase in ("final", "all"):
        do_final(cfg, dry_run, ext_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
