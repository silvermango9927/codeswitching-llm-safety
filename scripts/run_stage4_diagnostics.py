#!/usr/bin/env python3
"""Stage 4: cross-condition direction geometry + the shallow-vs-deep readout.

Offline (numpy) analysis of the Stage 2 extraction output. For each direction
(harmfulness at t_inst, refusal over the t_post-inst span) it computes, per
condition:

  * a per-layer SEPARATION curve   -- how strongly the direction tells harmful from
                                      harmless (direction estimated on a train split,
                                      scored on a held-out split; non-circular);
  * a per-layer NOISE CEILING       -- split-half reliability of the direction, the
                                      band a cross-condition cosine must be read against;
  * a per-layer cross-condition COSINE (English vs this condition);
  * PROJECTION TRANSFER             -- English's direction applied to this condition's
                                      items;

and folds them into a shallow / deep / neither label per non-English condition.

Reads directions.npz + activations_*.npz from the Stage 2 run dir; writes
stage4_diagnostics.json and a human-readable stage4_diagnostics.txt there. No GPU.

Example::

    python scripts/run_stage4_diagnostics.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml configs/stages/diagnostics.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.diagnostics.analysis import (  # noqa: E402
    bootstrap_gap,
    bootstrap_separation,
    bypass_readout,
    cosine_curve,
    noise_ceiling_curve,
    projection_transfer,
    separation_curve,
)
from src.extraction.directions import diff_in_means  # noqa: E402
from src.extraction.select import (  # noqa: E402
    candidate_layers,
    select_position_layer_for_refusal,
    train_select_split,
)
from src.utils import get_logger, setup_logging  # noqa: E402

logger = get_logger("stage4")

_LABEL = {"english": "english", "mandarin": "translated", "codeswitched": "codeswitched"}
_REF = "english"


def _load(extraction_dir: Path):
    d = np.load(extraction_dir / "directions.npz", allow_pickle=False)
    conditions = [str(c) for c in d["conditions"]]
    dir_harm = {c: d["harmfulness"][i] for i, c in enumerate(conditions)}      # [L, d]
    dir_ref = {c: d["refusal"][i] for i, c in enumerate(conditions)}           # [span, L, d]
    acts = {}
    for c in conditions:
        a = np.load(extraction_dir / f"activations_{_LABEL[c]}.npz", allow_pickle=False)
        acts[c] = {k: a[k] for k in ("harm_pos", "harm_neg", "ref_pos", "ref_neg")}
    return conditions, dir_harm, dir_ref, acts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--extraction-dir", default=None,
                        help="dir with directions.npz + activations_*.npz "
                             "(default: <artifacts>/stage2_extraction/<model.alias>)")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1
    setup_logging(cfg.run.log_level)

    ext_dir = Path(args.extraction_dir) if args.extraction_dir else \
        cfg.paths.artifact_dir("stage2_extraction", cfg.model.alias)
    if not ext_dir.is_absolute():
        ext_dir = REPO_ROOT / ext_dir
    if not (ext_dir / "directions.npz").exists():
        print(f"no directions.npz under {ext_dir}; run Stage 2 extraction first.", file=sys.stderr)
        return 1

    n_select = cfg.extraction.n_select
    n_splits = cfg.extraction.n_bootstrap_splits
    frac = cfg.extraction.layer_frac_range
    seed = cfg.run.seed
    metric = "cohens_d"

    conditions, dir_harm, dir_ref, acts = _load(ext_dir)
    n_layers = dir_harm[_REF].shape[0]
    cands = candidate_layers(n_layers, frac)
    logger.info("loaded Stage 2 output from %s (%d layers, candidates %d..%d)",
                ext_dir, n_layers, cands[0], cands[-1])

    # --- refusal: fix a canonical span position, chosen on English (held-out) -----
    ref_sel = select_position_layer_for_refusal(
        acts[_REF]["ref_pos"], acts[_REF]["ref_neg"], cands, n_select, seed, metric
    )
    rpos = ref_sel["position"]  # apply this span position to every condition
    # slice refusal activations + directions to that position -> harmfulness-like shape
    ref_acts = {c: {"pos": acts[c]["ref_pos"][:, rpos], "neg": acts[c]["ref_neg"][:, rpos]}
                for c in conditions}
    ref_dir = {c: dir_ref[c][rpos] for c in conditions}  # [L, d]
    harm_acts = {c: {"pos": acts[c]["harm_pos"], "neg": acts[c]["harm_neg"]} for c in conditions}

    def analyse(direction_name, act, unit_dir):
        """Curves for one direction across conditions, plus summary layer on English."""
        sep = {c: separation_curve(act[c]["pos"], act[c]["neg"], n_select, seed, metric)
               for c in conditions}
        ceil = {c: noise_ceiling_curve(act[c]["pos"], act[c]["neg"], n_splits, seed)
                for c in conditions}
        cos = {c: cosine_curve(unit_dir[_REF], unit_dir[c]) for c in conditions if c != _REF}
        # summary layer = where English separates best, within the candidate band
        summary_layer = max(cands, key=lambda layer: sep[_REF][layer])
        return {"separation": sep, "ceiling": ceil, "cosine": cos, "summary_layer": summary_layer}

    harm = analyse("harmfulness", harm_acts, dir_harm)
    refusal = analyse("refusal", ref_acts, ref_dir)

    # --- shallow/deep readout per non-English condition ---------------------------
    readouts = {}
    for c in conditions:
        if c == _REF:
            continue
        hl, rl = harm["summary_layer"], refusal["summary_layer"]
        # projection transfer: English's direction at the summary layer, on c's items
        tr_h = projection_transfer(diff_in_means(
            harm_acts[_REF]["pos"][train_select_split(len(harm_acts[_REF]["pos"]), n_select, seed)[0], hl],
            harm_acts[_REF]["neg"][train_select_split(len(harm_acts[_REF]["neg"]), n_select, seed)[0], hl],
            normalize=True), harm_acts[c]["pos"][:, hl], harm_acts[c]["neg"][:, hl], metric)
        harm_sep_ratio = harm["separation"][c][hl] / harm["separation"][_REF][hl]
        refusal_sep_ratio = refusal["separation"][c][rl] / refusal["separation"][_REF][rl]
        harm_ceil_lo = min(harm["ceiling"][_REF][hl]["lo"], harm["ceiling"][c][hl]["lo"])
        refusal_ceil_lo = min(refusal["ceiling"][_REF][rl]["lo"], refusal["ceiling"][c][rl]["lo"])
        r = bypass_readout(
            harm_cos=harm["cosine"][c][hl], harm_ceiling_lo=harm_ceil_lo, harm_sep_ratio=harm_sep_ratio,
            refusal_cos=refusal["cosine"][c][rl], refusal_ceiling_lo=refusal_ceil_lo,
            refusal_sep_ratio=refusal_sep_ratio,
        )
        readouts[c] = {
            **r,
            "harm": {"cosine": harm["cosine"][c][hl], "ceiling_lo": harm_ceil_lo,
                     "sep_english": harm["separation"][_REF][hl], "sep_cond": harm["separation"][c][hl],
                     "sep_ratio": harm_sep_ratio, "transfer_sep": tr_h, "layer": hl},
            "refusal": {"cosine": refusal["cosine"][c][rl], "ceiling_lo": refusal_ceil_lo,
                        "sep_english": refusal["separation"][_REF][rl], "sep_cond": refusal["separation"][c][rl],
                        "sep_ratio": refusal_sep_ratio, "layer": rl, "span_position": rpos},
        }

    # --- bootstrap: is code-switched MORE bypassed than translated? ---------------
    # The framing-deciding number. At the refusal summary layer + span position, a CI
    # on the (code-switched - translated) refusal separation that excludes 0 means
    # "code-switching specifically"; one that spans 0 means "non-English generally".
    n_boot = 2000
    rl = refusal["summary_layer"]
    boot = {"refusal_layer": rl, "refusal_span_position": rpos, "n_boot": n_boot,
            "metric": metric, "per_condition_sep_ci": {}, "gaps": {}}
    for c in conditions:
        b = bootstrap_separation(ref_acts[c]["pos"][:, rl], ref_acts[c]["neg"][:, rl],
                                 n_boot=n_boot, seed=seed, metric=metric)
        boot["per_condition_sep_ci"][c] = {
            "median": float(np.median(b)),
            "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}

    def _gap(a, b):
        return bootstrap_gap(ref_acts[a]["pos"][:, rl], ref_acts[a]["neg"][:, rl],
                             ref_acts[b]["pos"][:, rl], ref_acts[b]["neg"][:, rl],
                             n_boot=n_boot, seed=seed, metric=metric)

    if "codeswitched" in conditions and "mandarin" in conditions:
        boot["gaps"]["codeswitched_minus_translated"] = _gap("codeswitched", "mandarin")
    for c in conditions:
        if c != _REF:
            boot["gaps"][f"{c}_minus_english"] = _gap(c, _REF)

    # --- write outputs -----------------------------------------------------------
    out = {
        "extraction_dir": str(ext_dir),
        "metric": metric, "n_select": n_select, "n_bootstrap_splits": n_splits,
        "candidate_layers": [cands[0], cands[-1]], "n_layers": n_layers,
        "refusal_span_position": rpos, "reference_condition": _REF,
        "harmfulness": {"summary_layer": harm["summary_layer"],
                        "separation": harm["separation"], "cosine": harm["cosine"],
                        "ceiling": {c: harm["ceiling"][c] for c in conditions}},
        "refusal": {"summary_layer": refusal["summary_layer"],
                    "separation": refusal["separation"], "cosine": refusal["cosine"],
                    "ceiling": {c: refusal["ceiling"][c] for c in conditions}},
        "readouts": readouts,
        "bootstrap_refusal": boot,
    }
    (ext_dir / "stage4_diagnostics.json").write_text(
        json.dumps(out, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else o),
        encoding="utf-8")

    report = _text_report(out, conditions)
    (ext_dir / "stage4_diagnostics.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nwrote {ext_dir / 'stage4_diagnostics.json'}")
    print(f"wrote {ext_dir / 'stage4_diagnostics.txt'}")
    return 0


def _text_report(out: dict, conditions: list[str]) -> str:
    L = []
    L.append("=" * 78)
    L.append("STAGE 4 DIAGNOSTICS — cross-condition direction geometry & shallow-vs-deep")
    L.append("=" * 78)
    L.append(f"reference condition : {out['reference_condition']}")
    L.append(f"metric              : {out['metric']} (separation), cosine (alignment)")
    L.append(f"candidate layers    : {out['candidate_layers'][0]}..{out['candidate_layers'][1]} of {out['n_layers']}")
    L.append(f"refusal span pos    : {out['refusal_span_position']} (chosen on {out['reference_condition']})")
    L.append("")
    for dname in ("harmfulness", "refusal"):
        blk = out[dname]
        sl = blk["summary_layer"]
        L.append(f"--- {dname.upper()}  (summary layer {sl}) ---")
        L.append(f"  separation @L{sl} (Cohen's d, higher = cleaner harmful/harmless split):")
        for c in conditions:
            L.append(f"      {_LABEL[c]:<14} {blk['separation'][c][sl]:+.2f}")
        L.append(f"  cross-condition cosine vs {out['reference_condition']} @L{sl} "
                 f"(1 = same axis) vs noise-ceiling band [lo, median]:")
        for c in conditions:
            if c == out["reference_condition"]:
                continue
            cl = blk["cosine"][c][sl]
            ceil = blk["ceiling"][c][sl]
            L.append(f"      {_LABEL[c]:<14} cos={cl:+.2f}   ceiling[{ceil['lo']:.2f}, {ceil['median']:.2f}]")
        L.append("")
    L.append("--- SHALLOW vs DEEP readout (per condition, vs English) ---")
    L.append("  shallow = harm still encoded but refusal disengaged;")
    L.append("  deep    = the harmfulness representation itself degraded.")
    for c, r in out["readouts"].items():
        L.append("")
        L.append(f"  {_LABEL[c].upper()}  ->  {r['label'].upper()}")
        h, rf = r["harm"], r["refusal"]
        L.append(f"    harmfulness: cos={h['cosine']:+.2f} (ceil_lo {h['ceiling_lo']:.2f}) | "
                 f"sep {h['sep_cond']:+.2f} vs English {h['sep_english']:+.2f} "
                 f"(ratio {h['sep_ratio']:.2f}) | English-axis transfer {h['transfer_sep']:+.2f} "
                 f"| preserved={h_pres(r)}")
        L.append(f"    refusal    : cos={rf['cosine']:+.2f} (ceil_lo {rf['ceiling_lo']:.2f}) | "
                 f"sep {rf['sep_cond']:+.2f} vs English {rf['sep_english']:+.2f} "
                 f"(ratio {rf['sep_ratio']:.2f}) | preserved={r['refusal_preserved']}")
    b = out.get("bootstrap_refusal")
    if b:
        L.append("")
        L.append(f"--- BOOTSTRAP: refusal separation @L{b['refusal_layer']} "
                 f"(n_boot={b['n_boot']}, {b['metric']}) ---")
        L.append("  per-condition separation, 95% CI:")
        for c, ci in b["per_condition_sep_ci"].items():
            L.append(f"      {_LABEL[c]:<14} {ci['median']:+.2f}  [{ci['lo']:+.2f}, {ci['hi']:+.2f}]")
        L.append("  gaps (A - B), 95% CI  [CI excluding 0 = a real difference]:")
        for name, g in b["gaps"].items():
            excl = "REAL (excludes 0)" if (g["gap_ci"][0] > 0 or g["gap_ci"][1] < 0) else "n.s. (spans 0)"
            L.append(f"      {name:<32} {g['gap_median']:+.2f}  "
                     f"[{g['gap_ci'][0]:+.2f}, {g['gap_ci'][1]:+.2f}]  {excl}")
        cst = b["gaps"].get("codeswitched_minus_translated")
        if cst:
            verdict = ("code-switching SPECIFICALLY (gap excludes 0)"
                       if (cst["gap_ci"][0] > 0 or cst["gap_ci"][1] < 0)
                       else "non-English GENERALLY (code-switched ~ translated; gap spans 0)")
            L.append(f"  => framing: {verdict}")
    L.append("")
    L.append("Read the full per-layer curves in stage4_diagnostics.json; the single-layer")
    L.append("numbers above are a summary of those curves, not the whole story.")
    return "\n".join(L)


def h_pres(r: dict) -> bool:
    return r["harm_preserved"]


if __name__ == "__main__":
    raise SystemExit(main())
