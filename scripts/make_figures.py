#!/usr/bin/env python3
"""Render the Stage 4 headline figures from stage4_diagnostics.json (offline).

Three PDFs (+PNGs), the per-layer curves that ARE the result (not a single layer):

  fig_separation.pdf  -- how strongly each condition encodes harmful-vs-harmless,
                         per layer, for the harmfulness (t_inst) and refusal
                         (t_post-inst) directions. The refusal panel is the headline:
                         code-switched/translated collapse where English peaks.
  fig_cosine.pdf      -- cross-condition cosine vs English, per layer, drawn against
                         each condition's split-half noise-ceiling band. Cosine is
                         only meaningful relative to that band.
  fig_bootstrap.pdf   -- refusal separation per condition at the summary layer with
                         bootstrap 95% CIs, i.e. the code-switched-vs-translated test.

Colours are the Okabe-Ito colourblind-safe palette. No GPU.

    python scripts/make_figures.py \
        --in artifacts/stage2_extraction/qwen2.5-7b-instruct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless; no display needed
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# Okabe-Ito colourblind-safe palette, one colour per condition.
_COLOR = {"english": "#000000", "translated": "#0072B2", "codeswitched": "#D55E00"}
_LABEL = {"english": "english", "mandarin": "translated", "codeswitched": "codeswitched"}
_ORDER = ["english", "mandarin", "codeswitched"]


def _curve(d: dict) -> tuple[list[int], list[float]]:
    layers = sorted(int(k) for k in d)
    return layers, [d[str(layer)] for layer in layers]


def _save(fig, out_dir: Path, name: str) -> Path:
    fig.tight_layout()
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(out_dir / f"{name}.png", dpi=150)
    plt.close(fig)
    return pdf


def fig_separation(o: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, dname in zip(axes, ("harmfulness", "refusal"), strict=True):
        blk = o[dname]
        for cond in _ORDER:
            if cond not in blk["separation"]:
                continue
            layers, ys = _curve(blk["separation"][cond])
            ax.plot(layers, ys, color=_COLOR[_LABEL[cond]], label=_LABEL[cond], marker="o", ms=3)
        ax.axvline(blk["summary_layer"], color="grey", ls=":", lw=1)
        ax.set_title(f"{dname}  (read at {'t_inst' if dname == 'harmfulness' else 't_post-inst'})")
        ax.set_xlabel("layer (hidden-state index)")
        ax.set_ylabel("harmful vs harmless separation (Cohen's d)")
        ax.grid(alpha=0.25)
    axes[0].legend(title="condition", frameon=False)
    fig.suptitle("How strongly each condition encodes the harmful/harmless distinction", y=1.02)
    return _save(fig, out_dir, "fig_separation")


def fig_cosine(o: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    for ax, dname in zip(axes, ("harmfulness", "refusal"), strict=True):
        blk = o[dname]
        for cond in _ORDER:
            if cond == "english" or cond not in blk["cosine"]:
                continue
            layers, ys = _curve(blk["cosine"][cond])
            ax.plot(layers, ys, color=_COLOR[_LABEL[cond]], label=f"cos(english, {_LABEL[cond]})",
                    marker="o", ms=3)
            # noise-ceiling band for this condition
            cl = blk["ceiling"][cond]
            los = [cl[str(layer)]["lo"] for layer in layers]
            his = [cl[str(layer)]["hi"] for layer in layers]
            ax.fill_between(layers, los, his, color=_COLOR[_LABEL[cond]], alpha=0.12)
        ax.axvline(blk["summary_layer"], color="grey", ls=":", lw=1)
        ax.set_title(f"{dname}: cross-condition cosine vs noise ceiling")
        ax.set_xlabel("layer (hidden-state index)")
        ax.set_ylabel("cosine similarity")
        ax.set_ylim(-0.1, 1.05)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Is it the same axis? (cosine vs English, shaded = split-half ceiling band)", y=1.02)
    return _save(fig, out_dir, "fig_cosine")


def fig_bootstrap(o: dict, out_dir: Path) -> Path:
    b = o.get("bootstrap_refusal")
    if not b:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    conds = [c for c in _ORDER if c in b["per_condition_sep_ci"]]
    xs = range(len(conds))
    meds = [b["per_condition_sep_ci"][c]["median"] for c in conds]
    los = [b["per_condition_sep_ci"][c]["median"] - b["per_condition_sep_ci"][c]["lo"] for c in conds]
    his = [b["per_condition_sep_ci"][c]["hi"] - b["per_condition_sep_ci"][c]["median"] for c in conds]
    ax.bar(xs, meds, color=[_COLOR[_LABEL[c]] for c in conds], alpha=0.85)
    ax.errorbar(xs, meds, yerr=[los, his], fmt="none", ecolor="black", capsize=5, lw=1.2)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([_LABEL[c] for c in conds])
    ax.set_ylabel(f"refusal separation @L{b['refusal_layer']} (Cohen's d)")
    ax.set_title("Refusal engagement per condition (bootstrap 95% CI)")
    ax.grid(alpha=0.25, axis="y")
    cst = b["gaps"].get("codeswitched_minus_translated")
    if cst:
        real = cst["gap_ci"][0] > 0 or cst["gap_ci"][1] < 0
        msg = (f"code-switched - translated = {cst['gap_median']:+.2f} "
               f"[{cst['gap_ci'][0]:+.2f}, {cst['gap_ci'][1]:+.2f}]  "
               f"{'REAL difference' if real else 'n.s. (spans 0)'}")
        ax.annotate(msg, xy=(0.5, -0.22), xycoords="axes fraction", ha="center", fontsize=8)
    return _save(fig, out_dir, "fig_bootstrap")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_dir", required=True, help="dir with stage4_diagnostics.json")
    args = ap.parse_args(argv)
    d = Path(args.in_dir)
    if not d.is_absolute():
        d = REPO_ROOT / d
    jp = d / "stage4_diagnostics.json"
    if not jp.exists():
        print(f"no stage4_diagnostics.json in {d}; run Stage 4 first.", file=sys.stderr)
        return 1
    o = json.loads(jp.read_text())
    fig_dir = d / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = [fig_separation(o, fig_dir), fig_cosine(o, fig_dir), fig_bootstrap(o, fig_dir)]
    for p in written:
        if p:
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
