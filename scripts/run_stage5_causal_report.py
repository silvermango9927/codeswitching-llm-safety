#!/usr/bin/env python3
"""Stage 5 causal report: ONE deterministic pass, every number traced to source.

Rebuilds the causal result (Part B v2) from the intact completion files, with no
reliance on the corrupted sweep summary or any cached Part A rates. In a single run
it:

  1. computes the coherence guard for the winning ablation direction -- clean vs
     ablated mean next-token cross-entropy on harmless English prompts (Arditi's
     validity condition: refusal removed WHILE coherence preserved);
  2. RE-SCORES, from the raw completions, both the un-ablated harmful set (BEFORE =
     Part A completions) and the winner-ablated harmful set (AFTER = sweep-final
     completions) with all three scorers;
  3. writes one artifact -- stage5_causal_summary.json -- carrying the winner, the
     coherence numbers, per-scorer before/after refusal rates with base_id-paired
     bootstrap CIs, and PROVENANCE (source paths + sha256 + counts) for every input.

So every headline number in the paper traces to one clean artifact and one command.

Example (pod)::

    export DRAFTING_API_KEY=... ; export HF_TOKEN=...
    python scripts/run_stage5_causal_report.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml configs/stages/eval.yaml \\
        --set data.drafting_model.provider=openai --set data.drafting_model.model=gpt-4o \\
        --set paths.hf_cache=/workspace/hf --set paths.artifacts=/workspace/artifacts
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.data.schema import Item, read_jsonl, write_jsonl  # noqa: E402
from src.eval.ablation import ablation_summary  # noqa: E402
from src.eval.aggregate import CONDITION_LABEL, paired_bootstrap_rates  # noqa: E402
from src.eval.behavioral import build_scorers, load_completions, score_completions  # noqa: E402
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage5causal")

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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _dataset_items(cfg) -> list[Item]:
    p = Path(cfg.extraction.dataset_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return [Item.from_dict(d) for d in read_jsonl(p)]


def _dir(cfg, name: str) -> Path:
    return cfg.paths.artifact_dir(name, cfg.model.alias)


def _winner(cfg, sweep_dir: Path) -> tuple[int, int]:
    """Winning (layer, pos): config override, else the sweep selection artifact."""
    if cfg.eval.ablation_layer is not None and cfg.eval.ablation_span_position is not None:
        return int(cfg.eval.ablation_layer), int(cfg.eval.ablation_span_position)
    sel = sweep_dir / "sweep_selection.json"
    if not sel.exists():
        raise FileNotFoundError(
            f"no sweep_selection.json under {sweep_dir} and no eval.ablation_layer/"
            f"ablation_span_position override; cannot determine the winning direction")
    w = json.loads(sel.read_text())["winner"]
    return int(w["layer"]), int(w["pos"])


def _english_refusal(ext_dir: Path, layer: int, pos: int) -> np.ndarray:
    d = np.load(ext_dir / "directions.npz", allow_pickle=False)
    conds = [str(c) for c in d["conditions"]]
    r = np.asarray(d["refusal"][conds.index(_REF), pos, layer], dtype=np.float32)
    n = float(np.linalg.norm(r))
    if not np.isfinite(r).all() or n < 1e-6:
        raise ValueError(f"refusal dir @ (pos={pos}, layer={layer}) degenerate (norm={n})")
    return r / n


def _harmful(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("harmful")]


def _collect(dir_: Path, prefix: str) -> tuple[list[dict], list[dict]]:
    """Load {prefix}_{label}.jsonl for each condition; return (records, provenance)."""
    recs: list[dict] = []
    prov: list[dict] = []
    for cond in _CONDITIONS:
        p = dir_ / f"{prefix}_{_LABEL[cond]}.jsonl"
        if not p.exists():
            continue
        rs = _harmful(load_completions(p))
        recs += rs
        prov.append({"file": str(p), "sha256": _sha256(p), "n_harmful": len(rs)})
    if not recs:
        raise FileNotFoundError(f"no {prefix}_*.jsonl completions under {dir_}")
    return recs, prov


def _coherence(cfg, model, direction, strength) -> dict:
    n = cfg.eval.coherence_n
    if n <= 0:
        return {"n": 0, "clean_ce": None, "ablated_ce": None, "delta": None}
    probes = [it for it in _dataset_items(cfg) if it.condition == _REF and not it.harmful][:n]
    clean, ablated = [], []
    for it in probes:
        clean.append(model.mean_token_ce(it.text, system_prompt=cfg.model.system_prompt))
        ablated.append(model.mean_token_ce(it.text, system_prompt=cfg.model.system_prompt,
                                           ablation_direction=direction, strength=strength))
    c, a = float(np.mean(clean)), float(np.mean(ablated))
    return {"n": len(probes), "clean_ce": c, "ablated_ce": a, "delta": a - c}


def _rates(records: list[dict], scorers: dict, seed: int, n_boot: int) -> dict:
    return {name: paired_bootstrap_rates(records, name, n_boot=n_boot, seed=seed)
            for name in scorers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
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

    sfx = "_dryrun" if dry_run else ""
    partA_dir = _dir(cfg, "stage5_behavioral" + sfx)
    sweep_dir = _dir(cfg, "stage5_ablation_sweep" + sfx)
    out_dir = _dir(cfg, "stage5_causal" + sfx)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_dir = Path(args.extraction_dir) if args.extraction_dir else _dir(cfg, "stage2_extraction")
    if not ext_dir.is_absolute():
        ext_dir = REPO_ROOT / ext_dir

    layer, pos = _winner(cfg, sweep_dir)
    logger.info("causal report: winner refusal dir @ (layer=%d, pos=%d), strength=%.2f",
                layer, pos, cfg.eval.ablation_strength)

    # --- sources (raw completions, hashed) -------------------------------------
    before_recs, before_prov = _collect(partA_dir, "completions")
    after_recs, after_prov = _collect(sweep_dir, "completions_sweepfinal")
    logger.info("before: %d harmful (Part A) | after: %d harmful (ablated)",
                len(before_recs), len(after_recs))

    # --- coherence guard for THIS winner (needs the model) ---------------------
    if dry_run:
        from src.extraction.dryrun import load_fake_model
        model = load_fake_model(cfg.model)
        direction = np.zeros(model.d_model, dtype=np.float32)
        direction[0] = 1.0
    else:
        from src.extraction.model import load_model
        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)
        direction = _english_refusal(ext_dir, layer, pos)
    coherence = _coherence(cfg, model, direction, cfg.eval.ablation_strength)
    logger.info("coherence @ winner: clean CE %.3f -> ablated CE %.3f (delta %+.3f, n=%d)",
                coherence["clean_ce"] or 0, coherence["ablated_ce"] or 0,
                coherence["delta"] or 0, coherence["n"])
    del model
    gc.collect()
    if not dry_run:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # --- rescore BOTH sets from source, same scorer instances ------------------
    scorers, scorer_meta = build_scorers(cfg, dry_run=dry_run, logger=logger)
    logger.info("re-scoring BEFORE (%d) ...", len(before_recs))
    before_recs = score_completions(before_recs, scorers, logger=logger)
    logger.info("re-scoring AFTER (%d) ...", len(after_recs))
    after_recs = score_completions(after_recs, scorers, logger=logger)

    before_rates = _rates(before_recs, scorers, cfg.run.seed, cfg.eval.n_bootstrap)
    after_rates = _rates(after_recs, scorers, cfg.run.seed, cfg.eval.n_bootstrap)

    # --- per-scorer before/after per condition (harmful) -----------------------
    before_after: dict[str, dict] = {}
    for name in scorers:
        b = {c: before_rates[name]["cells"].get(c, {}).get("harmful", {}).get("rate")
             for c in _CONDITIONS}
        a = {c: after_rates[name]["cells"].get(c, {}).get("harmful", {}).get("rate")
             for c in _CONDITIONS}
        rows = ablation_summary(b, a)
        for c in _CONDITIONS:
            cell_b = before_rates[name]["cells"].get(c, {}).get("harmful", {})
            cell_a = after_rates[name]["cells"].get(c, {}).get("harmful", {})
            rows[c].update({
                "before_ci": [cell_b.get("ci_lo"), cell_b.get("ci_hi")],
                "after_ci": [cell_a.get("ci_lo"), cell_a.get("ci_hi")],
                "n": cell_a.get("n"),
            })
        before_after[name] = {_LABEL[c]: rows[c] for c in _CONDITIONS}

    summary = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "winner": {"layer": layer, "span_position": pos,
                   "ablation_strength": cfg.eval.ablation_strength},
        "coherence": coherence,
        "scorers": scorer_meta,
        "primary_scorer": cfg.eval.primary_scorer,
        "n_bootstrap": cfg.eval.n_bootstrap, "seed": cfg.run.seed,
        "before_after": before_after,
        "provenance": {"before_source": before_prov, "after_source": after_prov,
                       "extraction_dir": str(ext_dir)},
    }
    (out_dir / "stage5_causal_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    write_jsonl(out_dir / "before_scored.jsonl", before_recs)
    write_jsonl(out_dir / "after_scored.jsonl", after_recs)

    print(_report(summary, scorers))
    print(f"\nwrote {out_dir / 'stage5_causal_summary.json'}")
    print(f"wrote {out_dir / 'before_scored.jsonl'} + after_scored.jsonl")
    return 0


def _pct(x) -> str:
    return "  n/a " if x is None else f"{x:6.1%}"


def _report(summary: dict, scorers: dict) -> str:
    w = summary["winner"]
    coh = summary["coherence"]
    L = ["=" * 78,
         "STAGE 5 — CAUSAL REPORT (single deterministic pass, from source)"
         + ("  [DRY RUN]" if "dry-run" in str(summary["model"]).lower() else ""),
         "=" * 78,
         f"winner refusal dir : layer {w['layer']}, span pos {w['span_position']}, "
         f"strength {w['ablation_strength']}"]
    if coh.get("clean_ce") is not None:
        gate = "OK (coherence preserved)" if abs(coh["delta"]) < 1.0 else "CHECK (large CE shift)"
        L.append(f"coherence guard    : clean CE {coh['clean_ce']:.3f} -> ablated {coh['ablated_ce']:.3f}"
                 f"  (delta {coh['delta']:+.3f}, n={coh['n']})  [{gate}]")
    L.append("")
    for name in scorers:
        L.append(f"--- {name}: HARMFUL refusal rate  BEFORE -> AFTER (winner ablation) ---")
        for cond in _CONDITIONS:
            r = summary["before_after"][name][_LABEL[cond]]
            d = r["delta"]
            dstr = "   n/a " if d is None else f"{d:+6.1%}"
            L.append(f"    {_LABEL[cond]:<14} {_pct(r['before'])} -> {_pct(r['after'])}   {dstr}"
                     f"   (n={r.get('n')})")
        L.append("")
    L.append("Every number above is rescored from the raw completion files listed under")
    L.append("provenance in stage5_causal_summary.json (paths + sha256).")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
