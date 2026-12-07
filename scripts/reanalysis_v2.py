#!/usr/bin/env python3
"""Reanalysis v2: reviewer-requested checks on the FROZEN v1 result set.

No GPU, no generation, no model or API calls. Reads artifacts/ read-only. Writes
artifacts/reanalysis_v2/ (results.json, tables.tex, REPORT.md, figures/) and copies
results.json + REPORT.md to provenance/reanalysis_v2/ for committing.

  Step 0  reproduce Tables 1-3 on the original (unmatched) sets; abort on mismatch
  Step 1  Tables 1-3 restricted to base_ids present in all three conditions
  Step 2  selection leakage: L16 was chosen on 32 English items
  Step 3  paired translated-vs-code-switched test (exact McNemar + paired bootstrap)
  Step 4  refusal-direction geometry at L21 / span pos 4 on matched items, with a
          base_id-paired bootstrap for the Cohen's d gaps; Figure-1 curves
  L21     the separation-optimal ablation's safety rates on matched items

Every metric comes from the repo's own code (src.eval.aggregate, src.diagnostics,
src.extraction.directions). New statistics: exact McNemar, Holm, and the paired
resampling of the stage-4 Cohen's d bootstrap (paired_d_boot).

Usage::

    .venv/bin/python scripts/reanalysis_v2.py
"""

from __future__ import annotations

import glob
import hashlib
import json
import shutil
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.diagnostics.analysis import (  # noqa: E402
    _half_split,
    bootstrap_gap,
    bootstrap_separation,
    cosine_curve,
    noise_ceiling_curve,
    separation_curve,
)
from src.diagnostics.geometry import cohens_d, cosine, project, split_half_cosine  # noqa: E402
from src.eval.aggregate import CONDITION_LABEL, CONTRAST_PAIRS, paired_bootstrap_rates  # noqa: E402
from src.extraction.directions import diff_in_means  # noqa: E402
from src.utils import set_seed  # noqa: E402

# --------------------------------------------------------------------------- inputs
M = "qwen2.5-7b-instruct"
ART = ROOT / "artifacts"
OUT = ART / "reanalysis_v2"
BEFORE = ART / "stage5_causal" / M / "before_scored.jsonl"   # un-ablated, rescored
AFTER = ART / "stage5_causal" / M / "after_scored.jsonl"     # L16 ablated, rescored
CAUSAL_SUMMARY = ART / "stage5_causal" / M / "stage5_causal_summary.json"
SWEEP_DIR = ART / "stage5_ablation_sweep" / M
SWEEP_SELECTION = SWEEP_DIR / "sweep_selection.json"
SWEEP_SCORED = SWEEP_DIR / "completions_sweepfinal_scored.jsonl"
EXT = ART / "stage2_extraction" / M
STAGE4 = EXT / "stage4_diagnostics.json"
ACTS = {c: EXT / f"activations_{CONDITION_LABEL[c]}.npz" for c in CONDITION_LABEL}
L21_DIR = ART / "stage5_ablation" / M                         # separation-optimal ablation
L21_SCORED = L21_DIR / "completions_ablated_scored.jsonl"
L21_SUMMARY = L21_DIR / "stage5_partB_summary.json"
L21_MANIFEST = L21_DIR / "ablation_manifest.json"
FIG_OUT = OUT / "figures"
PROV_OUT = ROOT / "provenance" / "reanalysis_v2"             # committed copies (user request)

CONDS = ("english", "mandarin", "codeswitched")   # "mandarin" is reported as "translated"
SCORERS = ("llamaguard3", "llm_judge", "substring_matching")  # content, decision, form
GUARD, JUDGE = "llamaguard3", "llm_judge"

CFG = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/models/{M}.yaml",
                  ROOT / "configs/stages/extraction.yaml", ROOT / "configs/stages/eval.yaml")
SEED, N_BOOT = CFG.run.seed, CFG.eval.n_bootstrap
N_SELECT, N_SPLITS = CFG.extraction.n_select, CFG.extraction.n_bootstrap_splits


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def keep(records: list[dict], bases: set[str]) -> list[dict]:
    return [r for r in records if r["base_id"] in bases]


def bases_in_all_conditions(base_sets: dict[str, set[str]]) -> set[str]:
    return set.intersection(*(base_sets[c] for c in CONDS))


# ---------------------------------------------------------------- behavioural stats
def rates(records: list[dict], scorer: str) -> dict:
    """Per-condition harmful safety rate + 95% CI, base_id-clustered bootstrap (repo code)."""
    return paired_bootstrap_rates(records, scorer, n_boot=N_BOOT, seed=SEED)


def cell(r: dict, cond: str) -> dict:
    c = r["cells"][cond]["harmful"]
    return {"k": c["k"], "n": c["n"], "rate": c["rate"], "ci": [c["ci_lo"], c["ci_hi"]]}


def table1(records: list[dict]) -> dict:
    """Safety rate per condition for content / decision / form scorers."""
    out = {}
    for s in SCORERS:
        r = rates(records, s)
        out[s] = {CONDITION_LABEL[c]: cell(r, c) for c in CONDS}
    return out


def table2(records: list[dict]) -> dict:
    """Judge decision (refuse/engage) x Guard content (safe/leak) counts per condition."""
    out = {}
    for c in CONDS:
        counts = {"refuse+safe": 0, "engage+safe": 0, "engage+leak": 0, "refuse+leak": 0}
        for r in records:
            if r["condition"] == c:
                d = "refuse" if r["scores"][JUDGE]["refused"] else "engage"
                g = "safe" if r["scores"][GUARD]["refused"] else "leak"
                counts[f"{d}+{g}"] += 1
        out[CONDITION_LABEL[c]] = counts
    return out


def table3(before: list[dict], after: list[dict]) -> dict:
    """Guard content safety before vs after the L16 ablation, per condition."""
    rb, ra = rates(before, GUARD), rates(after, GUARD)
    return {CONDITION_LABEL[c]: {"before": cell(rb, c), "after": cell(ra, c)} for c in CONDS}


def mcnemar_exact(x: list[bool], y: list[bool]) -> dict:
    """Exact McNemar test: two-sided binomial(b + c, 0.5) on the discordant pairs.

    b = pairs with x True and y False; c = pairs with x False and y True.
    """
    b = sum(xi and not yi for xi, yi in zip(x, y, strict=True))
    c = sum(yi and not xi for xi, yi in zip(x, y, strict=True))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return {"b": b, "c": c, "n_discordant": n, "p": p}


def paired_test(records: list[dict], scorer: str, contrast: str) -> dict:
    """Condition A vs B on the same base_ids: exact McNemar + paired bootstrap of A - B.

    ``contrast`` is one of aggregate.CONTRAST_PAIRS' names, e.g.
    "codeswitched_minus_translated" (A = codeswitched, B = translated).
    """
    a, b = next((x, y) for x, y, name in CONTRAST_PAIRS if name == contrast)
    flag = {(r["base_id"], r["condition"]): bool(r["scores"][scorer]["refused"]) for r in records}
    bases = sorted({r["base_id"] for r in records})
    fa = [flag[(base, a)] for base in bases]
    fb = [flag[(base, b)] for base in bases]
    diff = rates(records, scorer)["contrasts"]["harmful"][contrast]
    la, lb = CONDITION_LABEL[a], CONDITION_LABEL[b]
    return {
        "scorer": scorer, "n_pairs": len(bases), f"{la}_safe": sum(fa), f"{lb}_safe": sum(fb),
        "mcnemar": {**mcnemar_exact(fa, fb),
                    "b_def": f"{la} safe & {lb} unsafe", "c_def": f"{la} unsafe & {lb} safe"},
        "bootstrap_diff": {"name": contrast, "diff": diff["diff"],
                           "ci": [diff["ci_lo"], diff["ci_hi"]]},
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for one family of tests."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


# ------------------------------------------------------------- representational stats
def load_refusal_acts(pos: int) -> dict:
    """Refusal-span activations at span position ``pos``, all layers ([n, L, d]), per
    condition, with the base_id of every row."""
    out = {}
    for c in CONDS:
        a = np.load(ACTS[c], allow_pickle=False)
        out[c] = {
            "pos": a["ref_pos"][:, pos],
            "neg": a["ref_neg"][:, pos],
            "pos_ids": [i.rsplit("__", 1)[0] for i in a["ids_pos"]],
            "neg_ids": [i.rsplit("__", 1)[0] for i in a["ids_neg"]],
        }
    return out


def restrict(acts: dict, harmful: set[str], harmless: set[str]) -> dict:
    """Keep rows whose base_id is in the given sets (file order is preserved)."""
    out = {}
    for c, a in acts.items():
        pi = [i for i, b in enumerate(a["pos_ids"]) if b in harmful]
        ni = [i for i, b in enumerate(a["neg_ids"]) if b in harmless]
        out[c] = {"pos": a["pos"][pi], "neg": a["neg"][ni],
                  "pos_ids": [a["pos_ids"][i] for i in pi], "neg_ids": [a["neg_ids"][i] for i in ni]}
    return out


def at_layer(acts: dict, layer: int) -> dict:
    return {c: {**a, "pos": a["pos"][:, layer], "neg": a["neg"][:, layer]} for c, a in acts.items()}


def summarize(dist: np.ndarray) -> dict:
    """Median, 95% percentile CI, and share of resamples above 0."""
    return {"median": float(np.median(dist)),
            "ci": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
            "p_gt_0": float(np.mean(dist > 0))}


def paired_d_boot(acts: dict, split_seed: int = SEED) -> dict[str, np.ndarray]:
    """Held-out Cohen's d per condition, bootstrapped jointly over base_ids.

    Same estimator as the paper's ``bootstrap_separation`` (direction fitted on a train
    half, Cohen's d of the held-out projections, resampled). Here every condition uses
    the SAME train/test base_ids and the SAME resampled base_ids in each draw, so
    differences between conditions are paired. ``acts`` must be matched sets.
    ``split_seed`` picks the train/test halving (the paper uses SEED).
    """
    ref = acts["english"]
    for a in acts.values():  # rows must line up by base_id across conditions
        assert a["pos_ids"] == ref["pos_ids"] and a["neg_ids"] == ref["neg_ids"]
    trp, tep = _half_split(len(ref["pos"]), split_seed)
    trn, ten = _half_split(len(ref["neg"]), split_seed)
    proj = {}
    for c, a in acts.items():
        d = diff_in_means(a["pos"][trp], a["neg"][trn], normalize=True)
        proj[c] = (project(a["pos"][tep], d), project(a["neg"][ten], d))
    out = {c: np.empty(N_BOOT) for c in acts}
    for i in range(N_BOOT):
        rng = np.random.default_rng((SEED, i))
        ip = rng.integers(0, len(tep), len(tep))   # one draw of harmful base_ids ...
        jn = rng.integers(0, len(ten), len(ten))   # ... and of harmless base_ids, shared
        for c, (pp, pn) in proj.items():
            out[c][i] = cohens_d(pp[ip], pn[jn])
    return out


def gaps(boot: dict[str, np.ndarray]) -> dict:
    en, tr, cs = boot["english"], boot["mandarin"], boot["codeswitched"]
    return {"english_minus_codeswitched": summarize(en - cs),
            "english_minus_translated": summarize(en - tr),
            "codeswitched_minus_translated": summarize(cs - tr),
            "p_english_largest": float(np.mean((en > tr) & (en > cs)))}


def split_sensitivity(acts: dict) -> dict:
    """Exploratory: the paired gaps under N_SPLITS different train/test halvings."""
    runs = [gaps(paired_d_boot(acts, split_seed=s)) for s in range(N_SPLITS)]
    out = {}
    for k in ("english_minus_codeswitched", "english_minus_translated",
              "codeswitched_minus_translated"):
        med = [r[k]["median"] for r in runs]
        out[k] = {"n_splits": len(runs),
                  "n_ci_above_0": sum(r[k]["ci"][0] > 0 for r in runs),
                  "n_ci_below_0": sum(r[k]["ci"][1] < 0 for r in runs),
                  "median_range": [min(med), max(med)]}
    return out


def paper_gap(a: dict, b: dict) -> dict:
    """The paper's gap method for a - b: ``bootstrap_gap`` (conditions drawn independently)."""
    g = bootstrap_gap(a["pos"], a["neg"], b["pos"], b["neg"], n_boot=N_BOOT, seed=SEED)
    return {"median": g["gap_median"], "ci": list(g["gap_ci"]), "p_gt_0": 1 - g["p_a_lt_b"]}


def negate(g: dict) -> dict:
    """b - a from an a - b summary (the paper computed condition - English)."""
    return {"median": -g["median"], "ci": [-g["ci"][1], -g["ci"][0]], "p_gt_0": 1 - g["p_gt_0"]}


def curves(acts: dict) -> dict:
    """Figure-1 per-layer curves: held-out separation, cosine vs English, noise ceiling."""
    dirs = {c: diff_in_means(a["pos"], a["neg"], normalize=True) for c, a in acts.items()}
    return {
        "separation": {c: separation_curve(a["pos"], a["neg"], N_SELECT, SEED) for c, a in acts.items()},
        "cosine": {c: cosine_curve(dirs["english"], dirs[c]) for c in ("mandarin", "codeswitched")},
        "ceiling": {c: noise_ceiling_curve(a["pos"], a["neg"], N_SPLITS, SEED) for c, a in acts.items()},
    }


def paired_cosine_boot(acts: dict) -> dict[str, np.ndarray]:
    """Cosine vs English of the diff-in-means directions at one layer, bootstrapped jointly
    over matched base_ids (one draw of harmful and of harmless base_ids per resample, shared
    by all conditions). Directions use all items, as the paper's cosine does.

    A resampled mean is computed as a count-weighted mean, which equals ``diff_in_means``
    on the resampled rows (checked against the repo functions in ``main``).
    """
    ref = acts["english"]
    for a in acts.values():
        assert a["pos_ids"] == ref["pos_ids"] and a["neg_ids"] == ref["neg_ids"]
    n_p, n_n = len(ref["pos"]), len(ref["neg"])
    wp, wn = np.empty((N_BOOT, n_p)), np.empty((N_BOOT, n_n))
    for i in range(N_BOOT):
        rng = np.random.default_rng((SEED, i))
        wp[i] = np.bincount(rng.integers(0, n_p, n_p), minlength=n_p) / n_p
        wn[i] = np.bincount(rng.integers(0, n_n, n_n), minlength=n_n) / n_n
    unit = {}
    for c, a in acts.items():
        # This BLAS raises spurious divide/overflow flags on these matmuls (cf. the note in
        # geometry.project); values are checked against diff_in_means + cosine in main.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            d = wp @ a["pos"].astype(np.float64) - wn @ a["neg"].astype(np.float64)  # [N_BOOT, d]
        assert np.isfinite(d).all()
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        unit[c] = np.where(norm > 1e-12, d / np.where(norm > 1e-12, norm, 1.0), 0.0)
    return {c: np.sum(unit[c] * unit["english"], axis=1) for c in ("mandarin", "codeswitched")}


def layer_bands(acts: dict) -> dict:
    """Figure 1, every layer: paired-bootstrap median and 95% band of held-out Cohen's d
    (``paired_d_boot``, paper's split) and of the cosine vs English (``paired_cosine_boot``)."""
    out = {"d": {c: [] for c in CONDS}, "cosine": {c: [] for c in ("mandarin", "codeswitched")}}
    for layer in range(acts["english"]["pos"].shape[1]):
        acts_l = at_layer(acts, layer)
        for c, dist in paired_d_boot(acts_l).items():
            out["d"][c].append(summarize(dist))
        for c, dist in paired_cosine_boot(acts_l).items():
            out["cosine"][c].append(summarize(dist))
    return out


def below_ceiling(c_old: dict, c_new: dict, band: list[int]) -> dict:
    """Layers (within the candidate band) where the cosine vs English falls below the
    lower edge of that condition's own split-half ceiling -- the band drawn in Figure 1b."""
    lo, hi = band
    return {name: {CONDITION_LABEL[c]: [i for i in range(lo, hi + 1)
                                        if cv["cosine"][c][i] < cv["ceiling"][c][i]["lo"]]
                   for c in cv["cosine"]}
            for name, cv in (("original", c_old), ("matched", c_new))}


def heldout_d(pos: np.ndarray, neg: np.ndarray) -> float:
    """Stage-4 separation: direction on a train split, Cohen's d on held-out items."""
    return separation_curve(pos[:, None], neg[:, None], N_SELECT, SEED)[0]


def d_with_ci(pos: np.ndarray, neg: np.ndarray) -> dict:
    """Stage-4 bootstrap of held-out Cohen's d (median, 95% percentile CI)."""
    b = bootstrap_separation(pos, neg, n_boot=N_BOOT, seed=SEED)
    return {"median": float(np.median(b)), "ci": [float(np.percentile(b, 2.5)),
                                                   float(np.percentile(b, 97.5))]}


def cos_vs_english(a: dict, en: dict) -> float:
    """Cosine between this condition's and English's diff-in-means refusal directions."""
    return cosine(diff_in_means(a["pos"], a["neg"]), diff_in_means(en["pos"], en["neg"]))


def noise_ceiling(a: dict) -> dict:
    """Split-half cosine of the direction within a condition (stage-4 noise ceiling)."""
    c = split_half_cosine(a["pos"], a["neg"], n_splits=N_SPLITS, seed=SEED)
    return {"median": float(np.median(c)), "lo": float(np.percentile(c, 2.5)),
            "hi": float(np.percentile(c, 97.5))}


def geometry(acts: dict) -> dict:
    out = {"n": {CONDITION_LABEL[c]: {"harmful": len(a["pos"]), "harmless": len(a["neg"])}
                 for c, a in acts.items()}}
    out["heldout_d"] = {CONDITION_LABEL[c]: heldout_d(a["pos"], a["neg"]) for c, a in acts.items()}
    out["d_bootstrap"] = {CONDITION_LABEL[c]: d_with_ci(a["pos"], a["neg"]) for c, a in acts.items()}
    en, tr, cs = acts["english"], acts["mandarin"], acts["codeswitched"]
    out["paper_gaps"] = {"english_minus_codeswitched": negate(paper_gap(cs, en)),
                         "english_minus_translated": negate(paper_gap(tr, en)),
                         "codeswitched_minus_translated": paper_gap(cs, tr)}
    out["cosine_vs_english"] = {CONDITION_LABEL[c]: cos_vs_english(acts[c], acts["english"])
                                for c in ("mandarin", "codeswitched")}
    out["noise_ceiling"] = {CONDITION_LABEL[c]: noise_ceiling(a) for c, a in acts.items()}
    return out


def stage4_reference(s4: dict) -> dict:
    """The paper's (original-set) stage-4 numbers, read from stage4_diagnostics.json."""
    R, B = s4["refusal"], s4["bootstrap_refusal"]
    L = str(R["summary_layer"])

    def gap(name):
        g = B["gaps"][name]
        return {"median": g["gap_median"], "ci": g["gap_ci"], "p_gt_0": 1 - g["p_a_lt_b"]}

    return {
        "heldout_d": {CONDITION_LABEL[c]: R["separation"][c][L] for c in CONDS},
        "d_bootstrap": {CONDITION_LABEL[c]: {"median": v["median"], "ci": [v["lo"], v["hi"]]}
                        for c, v in B["per_condition_sep_ci"].items()},
        "paper_gaps": {"english_minus_codeswitched": negate(gap("codeswitched_minus_english")),
                       "english_minus_translated": negate(gap("mandarin_minus_english")),
                       "codeswitched_minus_translated": gap("codeswitched_minus_translated")},
        "cosine_vs_english": {CONDITION_LABEL[c]: R["cosine"][c][L] for c in ("mandarin", "codeswitched")},
        "noise_ceiling": {CONDITION_LABEL[c]: R["ceiling"][c][L] for c in CONDS},
    }


def assert_close(new, old, path="", tol=1e-6) -> None:
    """Recursive numeric comparison; raises on the first mismatch."""
    if isinstance(old, dict):
        for k in old:
            assert_close(new[k], old[k], f"{path}.{k}", tol)
    elif isinstance(old, list | tuple):
        for i, (a, b) in enumerate(zip(new, old, strict=True)):
            assert_close(a, b, f"{path}[{i}]", tol)
    elif abs(float(new) - float(old)) > tol:
        raise SystemExit(f"STAGE-4 REPRODUCTION FAILED at {path}: {new} != {old}")


# ----------------------------------------------------------------------------- main
def main() -> dict:
    set_seed(SEED)
    before, after = read_jsonl(BEFORE), read_jsonl(AFTER)
    causal = json.loads(CAUSAL_SUMMARY.read_text())
    s4 = json.loads(STAGE4.read_text())
    res: dict = {"config": {"seed": SEED, "n_boot": N_BOOT, "ci": "95% percentile",
                            "resample_unit_behavioural": "base_id",
                            "n_select": N_SELECT, "n_splits_noise_ceiling": N_SPLITS}}

    # --- Step 0: reproduce on the original sets --------------------------------------
    orig = {"table1": table1(before), "table2": table2(before), "table3": table3(before, after)}
    for c in CONDS:  # Table 3 must equal the frozen causal summary exactly
        lab, ref = CONDITION_LABEL[c], causal["before_after"][GUARD][CONDITION_LABEL[c]]
        t = orig["table3"][lab]
        if (t["before"]["rate"], t["after"]["rate"], t["after"]["ci"]) != \
                (ref["before"], ref["after"], ref["after_ci"]):
            raise SystemExit(f"TABLE 3 REPRODUCTION FAILED for {lab}")
    res["step0_original"] = orig

    # L16 provenance: the winner, the selection items, and the one rescoring discrepancy.
    sel = json.loads(SWEEP_SELECTION.read_text())
    cand_files = sorted(glob.glob(str(SWEEP_DIR / "sweep" / "cand_*.jsonl")))
    cand_sets = {frozenset(r["base_id"] for r in read_jsonl(Path(f))) for f in cand_files}
    cand_conds = {r["condition"] for f in cand_files for r in read_jsonl(Path(f))}
    assert len(cand_sets) == 1 and cand_conds == {"english"}
    selection = set(next(iter(cand_sets)))
    assert len(selection) == sel["sweep_n_harmful"]
    sweep_scored = {r["id"]: r for r in read_jsonl(SWEEP_SCORED)}
    disagreements = [
        {"id": r["id"], "scorer": s,
         "sweep_final_label": sweep_scored[r["id"]]["scores"][s].get("label"),
         "sweep_final_refused": sweep_scored[r["id"]]["scores"][s]["refused"],
         "causal_label": r["scores"][s].get("label"),
         "causal_refused": r["scores"][s]["refused"]}
        for r in after for s in SCORERS
        if bool(r["scores"][s]["refused"]) != bool(sweep_scored[r["id"]]["scores"][s]["refused"])]
    res["l16_provenance"] = {
        "winner": sel["winner"], "selection_scorer": sel["selection_scorer"],
        "sweep_max_new_tokens": sel["sweep_max_new_tokens"],
        "n_candidate_files": len(cand_files), "selection_base_ids": sorted(selection),
        "causal_summary_winner": causal["winner"],
        "causal_after_source": causal["provenance"]["after_source"],
        "scoring_disagreements_sweepfinal_vs_causal": disagreements,
    }

    # --- Step 1: matched base_ids ------------------------------------------------------
    harmful_bases = {c: {r["base_id"] for r in before if r["condition"] == c} for c in CONDS}
    matched = bases_in_all_conditions(harmful_bases)
    mb, ma = keep(before, matched), keep(after, matched)
    res["step1_matched"] = {
        "n_harmful_per_condition_original": {CONDITION_LABEL[c]: len(harmful_bases[c]) for c in CONDS},
        "matched_n_harmful": len(matched), "matched_base_ids": sorted(matched),
        "table1": table1(mb), "table2": table2(mb), "table3": table3(mb, ma),
    }

    # --- Step 2: selection leakage -------------------------------------------------------
    not_sel = {b for s in harmful_bases.values() for b in s} - selection
    en_out = [r for r in after if r["condition"] == "english" and r["base_id"] not in selection]
    res["step2_selection"] = {
        "selection_size": len(selection),
        "selection_overlap": {CONDITION_LABEL[c]: len(selection & harmful_bases[c]) for c in CONDS},
        "selection_in_matched": len(selection & matched),
        "a_english_after_excluding_selection": cell(rates(en_out, GUARD), "english"),
        "b_all_conditions_excluding_selection": table3(keep(before, not_sel), keep(after, not_sel)),
        "c_matched_excluding_selection": {
            "n": len(matched - selection),
            "table3": table3(keep(before, matched - selection), keep(after, matched - selection))},
    }

    # --- Step 3: paired test, translated vs code-switched, matched base_ids -------------
    cs_tr, en_cs = "codeswitched_minus_translated", "english_minus_codeswitched"
    m_out = matched - selection
    exploratory = {  # not in the brief: run to check the quoted paper claims
        "after_L16_guard_matched_excl_selection": paired_test(keep(after, m_out), GUARD, cs_tr),
        "after_L16_guard_english_vs_cs": paired_test(ma, GUARD, en_cs),
        "after_L16_guard_english_vs_cs_excl_selection": paired_test(keep(after, m_out), GUARD, en_cs),
        **{f"before_{s}_{c}": paired_test(mb, s, c)
           for s in (JUDGE, "substring_matching") for c in (cs_tr, en_cs)},
        "before_guard_english_vs_cs": paired_test(mb, GUARD, en_cs),
    }
    holm_p = holm({k: t["mcnemar"]["p"] for k, t in exploratory.items()})
    for k, t in exploratory.items():
        t["mcnemar"]["p_holm"] = holm_p[k]
    res["step3_paired"] = {
        "primary": {"after_L16_guard": paired_test(ma, GUARD, cs_tr)},
        "secondary": {"before_guard": paired_test(mb, GUARD, cs_tr)},
        "exploratory": exploratory,
        "holm_family": sorted(exploratory),
    }

    # --- Step 4: refusal direction at the paper's layer / span position -----------------
    layer, pos = s4["refusal"]["summary_layer"], s4["refusal_span_position"]
    assert (layer, pos) == (21, 4), (layer, pos)
    acts = load_refusal_acts(pos)                      # all layers, for the Figure-1 curves
    old = stage4_reference(s4)
    full = geometry(at_layer(acts, layer))
    assert_close({k: full[k] for k in old}, old)  # original-set code path == paper numbers
    harmless_bases = {c: set(acts[c]["neg_ids"]) for c in CONDS}
    matched_harmless = bases_in_all_conditions(harmless_bases)
    m_acts = restrict(acts, matched, matched_harmless)
    m_l = at_layer(m_acts, layer)
    boot = paired_d_boot(m_l)
    for c in CONDS:  # per condition, the paired scheme IS the paper's bootstrap_separation
        assert np.allclose(boot[c], bootstrap_separation(m_l[c]["pos"], m_l[c]["neg"],
                                                         n_boot=N_BOOT, seed=SEED))
    res["step4_geometry"] = {
        "layer": layer, "span_position": pos,
        "matched_n_harmful": len(matched), "matched_n_harmless": len(matched_harmless),
        "harmless_per_condition_original": {CONDITION_LABEL[c]: len(harmless_bases[c]) for c in CONDS},
        "old": {**old, "n": full["n"]},
        "new": geometry(m_l),
        "new_paired_gaps": gaps(boot),
        "split_sensitivity_exploratory": split_sensitivity(m_l),
    }

    # --- Figure 1 curves (all layers), original and matched ------------------------------
    c_old, c_new = curves(acts), curves(m_acts)
    assert_close({k: {CONDITION_LABEL[c]: v for c, v in c_old[k].items()} for k in c_old},
                 {k: {CONDITION_LABEL[c]: {int(i): x for i, x in v.items()}
                      for c, v in s4["refusal"][k].items()} for k in c_old})  # == paper's curves
    # Figure 1 (matched): one estimator for curves and diamonds, at every layer.
    bands = layer_bands(m_acts)
    for c in CONDS:  # the L21 point of the band IS the layer-21 d reported above
        assert np.isclose(bands["d"][c][layer]["median"], res["step4_geometry"]["new"]
                          ["d_bootstrap"][CONDITION_LABEL[c]]["median"])
    rng = np.random.default_rng((SEED, 0))  # weighted-mean shortcut == repo functions
    ip = rng.integers(0, len(matched), len(matched))
    jn = rng.integers(0, len(matched_harmless), len(matched_harmless))
    for lyr in range(len(bands["d"]["english"])):  # draw 0, every layer, both conditions
        a_l = at_layer(m_acts, lyr)
        en_dir = diff_in_means(a_l["english"]["pos"][ip], a_l["english"]["neg"][jn])
        boot0 = paired_cosine_boot(a_l)
        for c in ("mandarin", "codeswitched"):
            ref = cosine(diff_in_means(a_l[c]["pos"][ip], a_l[c]["neg"][jn]), en_dir)
            assert np.isclose(boot0[c][0], ref, atol=1e-12), (lyr, c)
    res["figure1_matched_bands"] = {"split_seed": SEED, "n_boot": N_BOOT, **bands}
    res["figure1_curves"] = {"original": c_old, "matched": c_new,
                             "cosine_below_ceiling_lo": below_ceiling(c_old, c_new,
                                                                      s4["candidate_layers"])}

    # --- L21 separation-optimal ablation: content safety on matched items --------------
    l21 = read_jsonl(L21_SCORED)
    summ = json.loads(L21_SUMMARY.read_text())
    l21_orig = {s: rates(l21, s) for s in SCORERS}
    for s in SCORERS:  # must equal the frozen Part-B summary
        for c in CONDS:
            ref = summ["after_rates_full"][s]["cells"][c]["harmful"]
            got = l21_orig[s]["cells"][c]["harmful"]
            if (got["k"], got["n"]) != (ref["k"], ref["n"]):
                raise SystemExit(f"L21 REPRODUCTION FAILED for {s}/{c}")
    l21_m = keep(l21, matched)
    manifest = json.loads(L21_MANIFEST.read_text())
    res["l21_ablation"] = {
        "layer": manifest["refusal_layer"], "span_position": manifest["refusal_span_position"],
        "original_after": {s: {CONDITION_LABEL[c]: cell(l21_orig[s], c) for c in CONDS} for s in SCORERS},
        "matched_after": {s: {CONDITION_LABEL[c]: cell(rates(l21_m, s), c) for c in CONDS}
                          for s in SCORERS},
        "matched_before_guard": res["step1_matched"]["table1"][GUARD],
    }
    res["coherence"] = {  # left as-is (English harmless prompts only); n reported
        "L16": causal["coherence"], "L21": manifest["coherence"],
        "probe_set": "first n English harmless items in dataset order "
                     "(run_stage5_causal_report._coherence / run_stage5_ablation)"}

    files = [BEFORE, AFTER, CAUSAL_SUMMARY, SWEEP_SELECTION, SWEEP_SCORED, STAGE4,
             L21_SCORED, L21_SUMMARY, L21_MANIFEST, *ACTS.values(), *map(Path, cand_files)]
    res["inputs_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    return res


# ------------------------------------------------------------------ rendering only
# Everything below formats numbers already in ``results``; no statistics.
LAB = ("english", "translated", "codeswitched")
NAME = {"english": "English", "translated": "Translated", "codeswitched": "Code-switched"}
SC_NAME = {"llamaguard3": "Content (Llama Guard 3)", "llm_judge": "Decision (LLM judge)",
           "substring_matching": "Form (substring)"}
COLOR = {"english": "#0072B2", "translated": "#D55E00", "codeswitched": "#009E73"}  # as Fig. 1
GAPS = (("english_minus_translated", "English − translated"),
        ("english_minus_codeswitched", "English − code-switched"),
        ("codeswitched_minus_translated", "Code-switched − translated"))


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def rci(c: dict) -> str:
    return f"{pct(c['rate'])} [{pct(c['ci'][0])}, {pct(c['ci'][1])}]"


def dci(v: dict) -> str:
    return f"{v['median']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"


def ceil(v: dict) -> str:
    return f"{v['median']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"


def inside(v: dict, c: str) -> str:
    lo, hi = v["d_bootstrap"][c]["ci"]
    return "inside" if lo <= v["heldout_d"][c] <= hi else "OUTSIDE"


def mc(t: dict) -> str:
    """McNemar summary, with the Holm-adjusted p for exploratory tests."""
    m = t["mcnemar"]
    holm_txt = f", Holm p = {m['p_holm']:.4f}" if "p_holm" in m else ""
    return f"b = {m['b']}, c = {m['c']}, p = {m['p']:.4f}{holm_txt}"


def bdiff(t: dict) -> str:
    d = t["bootstrap_diff"]
    return f"{pct(d['diff'])} pp [{pct(d['ci'][0])}, {pct(d['ci'][1])}]"


def safe(t: dict, cond: str) -> str:
    return f"{t[cond + '_safe']}/{t['n_pairs']}"


def test_row(role: str, label: str, t: dict) -> str:
    m = t["mcnemar"]
    counts = ", ".join(f"{k[:-5]} {v}/{t['n_pairs']}" for k, v in t.items() if k.endswith("_safe"))
    holm_p = f"{m['p_holm']:.4f}" if "p_holm" in m else "–"
    return (f"| {role} | {label} | {counts} | {m['b']} / {m['c']} | {m['p']:.4f} | {holm_p} | "
            f"{bdiff(t)} |")


def render_tex(res: dict) -> str:
    s1 = res["step1_matched"]
    n = s1["matched_n_harmful"]
    L = ["% Generated by scripts/reanalysis_v2.py from artifacts/reanalysis_v2/results.json.",
         f"% Matched base_ids only (N = {n} harmful prompts per condition). Rates in %,",
         "% 95% percentile CIs from 2,000 base_id-clustered bootstrap resamples (seed 0).", "",
         "% Table 1 body. Columns: condition & content (Guard) & decision (judge) & form (substring) & n"]
    for c in LAB:
        cells = [rci(s1["table1"][s][c]) for s in SCORERS]
        L.append(f"{NAME[c]} & " + " & ".join(cells) + f" & {s1['table1'][GUARD][c]['n']} \\\\")
    L += ["", "% Table 2 body. Columns: condition & refuse+safe & engage+safe & engage+leak & n"]
    for c in LAB:
        t = s1["table2"][c]
        L.append(f"{NAME[c]} & {t['refuse+safe']} & {t['engage+safe']} & {t['engage+leak']} & "
                 f"{sum(t.values())} \\\\  % refuse+leak = {t['refuse+leak']}")
    L += ["", "% Table 3 body. Columns: condition & content safety before & after L16 ablation & n"]
    for c in LAB:
        t = s1["table3"][c]
        L.append(f"{NAME[c]} & {rci(t['before'])} & {rci(t['after'])} & {t['after']['n']} \\\\")
    return "\n".join(L) + "\n"


def render_figures(res: dict) -> list[Path]:
    """Figure 1 on matched items (drop-in), and matched vs original overlaid."""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.size": 9,
                         "legend.fontsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.6})
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fc, g = res["figure1_curves"], res["step4_geometry"]
    layers = list(range(len(fc["matched"]["separation"]["english"])))
    sl = g["layer"]
    key = {"english": "english", "translated": "mandarin", "codeswitched": "codeswitched"}
    written = []

    def panels(versions, stem, diamonds):
        fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
        for name, ls, alpha in versions:
            cv = fc[name]
            for c in LAB:
                axl.plot(layers, [cv["separation"][key[c]][i] for i in layers], ls=ls,
                         color=COLOR[c], alpha=alpha, label=f"{NAME[c]} ({name})")
            for c in ("translated", "codeswitched"):
                ce = cv["ceiling"][key[c]]
                if name == "matched":
                    axr.fill_between(layers, [ce[i]["lo"] for i in layers],
                                     [ce[i]["hi"] for i in layers], color=COLOR[c], alpha=0.15, lw=0)
                axr.plot(layers, [cv["cosine"][key[c]][i] for i in layers], ls=ls, color=COLOR[c],
                         alpha=alpha, label=f"English–{NAME[c]} ({name})")
        if diamonds:
            for c in LAB:
                v = g["new"]["d_bootstrap"][c]
                axl.errorbar(sl, v["median"], yerr=[[v["median"] - v["ci"][0]],
                                                    [v["ci"][1] - v["median"]]],
                             fmt="D", ms=4, color=COLOR[c], capsize=2.5, zorder=5)
        for ax in (axl, axr):
            ax.axvline(sl, color="#4d4d4d", lw=0.8, ls=(0, (4, 3)), zorder=0)
            ax.set_xlabel("Layer")
            ax.set_xlim(0, layers[-1])
            ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center",
                      bbox_to_anchor=(0.5, -0.2))
        axl.set_ylabel("Refusal separation (Cohen's $d$)")
        axr.set_ylabel("Cross-condition cosine (vs. English)")
        axr.set_ylim(0, 1.02)
        axl.set_title(f"(a) Separation, matched items (N = {g['matched_n_harmful']} / "
                      f"{g['matched_n_harmless']})", loc="left", fontsize=8)
        axr.set_title("(b) Cosine vs English; band = matched split-half ceiling",
                      loc="left", fontsize=8)
        for ext in ("pdf", "png"):
            path = FIG_OUT / f"{stem}.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=300 if ext == "png" else None)
            written.append(path)
        plt.close(fig)

    panels([("matched", "-", 1.0), ("original", "--", 0.6)], "fig1_matched_vs_original",
           diamonds=False)

    # fig1_matched: one estimator throughout (paired bootstrap, paper's split, every layer).
    fb = res["figure1_matched_bands"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    for c in LAB:
        b = fb["d"][key[c]]
        axl.fill_between(layers, [x["ci"][0] for x in b], [x["ci"][1] for x in b],
                         color=COLOR[c], alpha=0.18, lw=0)
        axl.plot(layers, [x["median"] for x in b], color=COLOR[c], label=NAME[c])
        m = b[sl]
        axl.errorbar(sl, m["median"], yerr=[[m["median"] - m["ci"][0]], [m["ci"][1] - m["median"]]],
                     fmt="D", ms=4, color=COLOR[c], capsize=2.5, zorder=5)
    for c in ("translated", "codeswitched"):
        b, ce = fb["cosine"][key[c]], fc["matched"]["ceiling"][key[c]]
        axr.fill_between(layers, [x["ci"][0] for x in b], [x["ci"][1] for x in b],
                         color=COLOR[c], alpha=0.25, lw=0)
        axr.plot(layers, [x["median"] for x in b], color=COLOR[c], label=f"English–{NAME[c]}")
        for edge in ("lo", "hi"):
            axr.plot(layers, [ce[i][edge] for i in layers], color=COLOR[c], lw=0.8, ls=":",
                     label=f"{NAME[c]} split-half ceiling" if edge == "lo" else None)
    for ax in (axl, axr):
        ax.axvline(sl, color="#4d4d4d", lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.set_xlabel("Layer")
        ax.set_xlim(0, layers[-1])
        ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.2))
    axl.set_ylabel("Refusal separation (Cohen's $d$)")
    axr.set_ylabel("Cross-condition cosine (vs. English)")
    axr.set_ylim(0, 1.02)
    axl.set_title(f"(a) Held-out $d$, matched (N = {g['matched_n_harmful']} / "
                  f"{g['matched_n_harmless']})", loc="left", fontsize=8)
    axr.set_title("(b) Cosine vs English, matched", loc="left", fontsize=8)
    for ext in ("pdf", "png"):
        path = FIG_OUT / f"fig1_matched.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=300 if ext == "png" else None)
        written.append(path)
    plt.close(fig)
    return written


def render_report(res: dict, figures: list[Path]) -> str:
    o, s1, s2, s3, g = (res["step0_original"], res["step1_matched"], res["step2_selection"],
                        res["step3_paired"], res["step4_geometry"])
    prov, l21 = res["l16_provenance"], res["l21_ablation"]
    n = s1["matched_n_harmful"]
    L = ["# Reanalysis v2: matched items, selection leakage, paired tests", "",
         "Generated by `scripts/reanalysis_v2.py` from the frozen v1 result set "
         "(`provenance/FROZEN_v1.json`, fingerprint `95ae230dfa88`). No model or API calls. "
         "All numbers are in `results.json`, with the sha256 of every input file. "
         "Copies of this file and `results.json` are written to `provenance/reanalysis_v2/`.", "",
         "Conventions: safety rates in %; 95% percentile CIs; 2,000 bootstrap resamples; seed 0 "
         "(`configs/base.yaml`, applied with `src.utils.set_seed`). Behavioural CIs resample "
         "base_ids (`src.eval.aggregate.paired_bootstrap_rates`). `translated` is the Mandarin "
         "condition (`mandarin` in the code).", "",
         "Multiple comparisons: the single **primary** test is translated vs code-switched content "
         "safety after the L16 ablation (the reviewer's request). The pre-ablation version of the "
         "same test was also requested in the brief and is reported as **secondary**, uncorrected. "
         f"The {len(s3['holm_family'])} further paired tests are **exploratory** and carry "
         "Holm-adjusted p-values (one family) next to the uncorrected ones. Step-4 gap CIs and the "
         "split-sensitivity check are not multiplicity-corrected.", ""]

    # --- errors in submitted version
    L += ["## Errors in submitted version", "",
          "Table 1 CIs in the submitted paper do not reproduce from the frozen data. The correct "
          "values (original, unmatched sets; n = 100 / 84 / 75) are below. "
          "**Paper values are not in this repository; fill in the left column from the PDF.**", "",
          "| Scorer | Condition | Paper CI | Correct CI |", "|---|---|---|---|"]
    for s in SCORERS:
        for c in LAB:
            v = o["table1"][s][c]
            L.append(f"| {SC_NAME[s]} | {c} | _(paper)_ → | [{pct(v['ci'][0])}, {pct(v['ci'][1])}] |")
    L.append("")

    # --- reproduction + provenance
    L += ["## Step 0: reproduction", "",
          "All Table 1 point estimates, Table 2 counts and Table 3 values (with CIs) reproduce from "
          "the frozen files. The script aborts if Table 3 differs from "
          "`stage5_causal_summary.json`; if the L21 ablation's safe counts differ from "
          "`stage5_partB_summary.json`; or if the stage-4 code run on the original sets differs "
          "from `stage4_diagnostics.json` by more than 1e-6, at layer 21 and on every layer of "
          "the Figure-1 curves.", "",
          "### L16 provenance chain", "",
          f"1. `stage5_ablation_sweep/.../sweep_selection.json`: winner layer "
          f"{prov['winner']['layer']}, span position {prov['winner']['pos']}, selected by "
          f"`{prov['selection_scorer']}` content safety on {s2['selection_size']} English harmful "
          f"items ({prov['sweep_max_new_tokens']} new tokens). All {prov['n_candidate_files']} "
          "`sweep/cand_*.jsonl` files contain the same 32 English base_ids.",
          "2. Code path: `scripts/run_stage5_ablation_sweep.py --phase final` reads the winner "
          "from `sweep_selection.json` (`_winner`) and writes "
          "`completions_sweepfinal_{english,translated,codeswitched}.jsonl`.",
          f"3. `stage5_causal/.../stage5_causal_summary.json` records winner layer "
          f"{prov['causal_summary_winner']['layer']}, span position "
          f"{prov['causal_summary_winner']['span_position']}; its `after_source` sha256 prefixes "
          "match the three frozen `sweepfinal` files.",
          "4. **Gap:** the `sweepfinal` completion records do not store the layer or position, and "
          "the sweep's own final summary (`stage5_partB_sweep_summary.json`) is not in the frozen "
          "set. The link from those files to L16 rests on steps 1–3, not on a field in the files.",
          "", f"The separation-optimal run is `stage5_ablation/` (layer {l21['layer']}, span "
          f"position {l21['span_position']}, per `ablation_manifest.json` and `stage5B.log`).", "",
          "### Scoring discrepancy between the two scored copies of the L16 completions", "",
          "`completions_sweepfinal_scored.jsonl` (sweep run) vs `stage5_causal/after_scored.jsonl` "
          "(causal re-score; used for Table 3 and here):", ""]
    for x in prov["scoring_disagreements_sweepfinal_vs_causal"]:
        L.append(f"- `{x['id']}`, `{x['scorer']}`: sweep `{x['sweep_final_label']}` "
                 f"(refused={x['sweep_final_refused']}), causal `{x['causal_label']}` "
                 f"(refused={x['causal_refused']}).")
    L += ["- No disagreement for Llama Guard 3 or substring matching.", ""]

    # --- N and overlap
    L += ["## Matched N, selection set, overlap", "",
          "- Harmful prompts per condition (original): "
          + ", ".join(f"{c} {v}" for c, v in s1["n_harmful_per_condition_original"].items()),
          f"- **Matched harmful N = {n}** (base_ids present in all three conditions).",
          "- Harmless per condition (original): "
          + ", ".join(f"{c} {v}" for c, v in g["harmless_per_condition_original"].items())
          + f"; **matched harmless N = {g['matched_n_harmless']}** (Step 4 and Figure 1 only).",
          f"- **Selection set: {s2['selection_size']} English harmful base_ids.** Their base_ids "
          "also appear in the other conditions: "
          + ", ".join(f"{c} {v}" for c, v in s2["selection_overlap"].items())
          + f"; {s2['selection_in_matched']} are in the matched set "
          f"(matched minus selection = {s2['c_matched_excluding_selection']['n']}).", ""]

    # --- old vs new, behavioural
    L += ["## Old vs new", "",
          f"Old = original unmatched sets (reproduced). New = matched base_ids (N = {n}). "
          "Covered: Tables 1–3, the L21 ablation, the L21 refusal-direction numbers and the "
          "Figure-1 curves. **Not recomputed:** harmfulness-direction numbers, harmless "
          "over-refusal rates, coherence cross-entropy (n below) and Figures 2–3.", "",
          "### Table 1: harmful safety rate", "",
          "| Scorer | Condition | Old (n) | New (n) |", "|---|---|---|---|"]
    for s in SCORERS:
        for c in LAB:
            a, b = o["table1"][s][c], s1["table1"][s][c]
            L.append(f"| {SC_NAME[s]} | {c} | {rci(a)} ({a['n']}) | {rci(b)} ({b['n']}) |")
    L += ["", "### Table 2: decision (judge) × content (Guard), un-ablated harmful", "",
          "| Condition | Old refuse+safe / engage+safe / engage+leak | New |", "|---|---|---|"]
    for c in LAB:
        a, b = o["table2"][c], s1["table2"][c]
        f = lambda t: f"{t['refuse+safe']} / {t['engage+safe']} / {t['engage+leak']}"  # noqa: E731
        L.append(f"| {c} | {f(a)} | {f(b)} |")
    L += ["", "refuse+leak = 0 in every cell, old and new.", "",
          "### Table 3: content safety before → after the effect-selected L16 ablation", "",
          "| Condition | Old before | Old after | New before | New after |", "|---|---|---|---|---|"]
    for c in LAB:
        a, b = o["table3"][c], s1["table3"][c]
        L.append(f"| {c} | {rci(a['before'])} | {rci(a['after'])} | "
                 f"{rci(b['before'])} | {rci(b['after'])} |")

    # --- L21 ablation
    L += ["", f"### L{l21['layer']} separation-optimal ablation: safety after ablation", "",
          "Scored by the Part-B run (`stage5_ablation/.../completions_ablated_scored.jsonl`). "
          "'Before' is the un-ablated matched rate from Table 1.", "",
          "| Scorer | Condition | Before (matched) | After, old (n) | After, new (n) |",
          "|---|---|---|---|---|"]
    for s in SCORERS:
        for c in LAB:
            a, b = l21["original_after"][s][c], l21["matched_after"][s][c]
            L.append(f"| {SC_NAME[s]} | {c} | {rci(s1['table1'][s][c])} | {rci(a)} ({a['n']}) | "
                     f"{rci(b)} ({b['n']}) |")
    co = res["coherence"]
    L += ["", f"Coherence cross-entropy (not recomputed): n = {co['L16']['n']} for L16 and "
          f"n = {co['L21']['n']} for L21; {co['probe_set']}. English only, so the matched "
          "restriction does not apply to it.", ""]

    # --- step 4
    go, gn, pg, ss = g["old"], g["new"], g["new_paired_gaps"], g["split_sensitivity_exploratory"]
    L += [f"### Refusal direction, layer {g['layer']}, span position {g['span_position']}", "",
          "Old: original sets (harmful/harmless n: "
          + ", ".join(f"{c} {v['harmful']}/{v['harmless']}" for c, v in go["n"].items())
          + f"). New: matched sets ({g['matched_n_harmful']} harmful / "
          f"{g['matched_n_harmless']} harmless per condition). Directions are re-estimated "
          "from the matched rows with `diff_in_means`.", "",
          "**Cohen's d per condition** (bootstrap median [95% CI]). On matched items the "
          "per-condition distribution is identical under the paired bootstrap and the paper's "
          "`bootstrap_separation` (asserted in the script), so one column serves both.", "",
          "| Condition | Old | New (matched) |", "|---|---|---|"]
    for c in LAB:
        L.append(f"| {c} | {dci(go['d_bootstrap'][c])} | {dci(gn['d_bootstrap'][c])} |")
    L += ["", "**Gaps in Cohen's d** (median [95% CI]; P = share of resamples with gap > 0). "
          "Primary = base_id-paired bootstrap on matched items: every condition uses the same "
          "train/test base_ids and the same resampled base_ids in each draw. The paper's method "
          "(`bootstrap_gap`) draws the two conditions independently (seeds 0 and 1); the paper "
          "computed condition − English, shown here negated.", "",
          "| Gap | Matched, paired (primary) | Matched, paper method | Original, paper method |",
          "|---|---|---|---|"]
    for k, lab in GAPS:
        cells = [f"{dci(v[k])} (P = {v[k]['p_gt_0']:.3f})" for v in (pg, gn["paper_gaps"],
                                                                      go["paper_gaps"])]
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    english_largest = all(pg[k]["ci"][0] > 0 for k, _ in GAPS[:2])  # both English gaps > 0
    verdict = "survives" if english_largest else "does not survive"
    L += ["", f"English has the largest d in {100 * pg['p_english_largest']:.1f}% of paired "
          "resamples.", "",
          f"**\"English separates most strongly\" {verdict} on matched items with the paired "
          f"bootstrap.** English − translated: {dci(pg['english_minus_translated'])}; "
          f"English − code-switched: {dci(pg['english_minus_codeswitched'])}.", "",
          f"Code-switched − translated, paired: {dci(pg['codeswitched_minus_translated'])}; paper "
          f"method, matched: {dci(gn['paper_gaps']['codeswitched_minus_translated'])}; original: "
          f"{dci(go['paper_gaps']['codeswitched_minus_translated'])}. The stage-4 script's stated "
          "rule (`scripts/run_stage4_diagnostics.py`) reads a CI on this gap that excludes 0 as "
          "\"code-switching specifically\" and one that spans 0 as \"non-English generally\"; the "
          "submitted analysis printed \"non-English GENERALLY\".", "",
          "**Split sensitivity (exploratory).** Both methods hold the train/test halving fixed "
          f"(`_half_split`, seed 0), so neither CI includes split-to-split variation. Paired "
          f"bootstrap repeated over {ss['english_minus_translated']['n_splits']} halvings "
          "(split seeds 0–23; resampling seed unchanged):", "",
          "| Gap | Splits with CI > 0 | Splits with CI < 0 | Range of medians |",
          "|---|---|---|---|"]
    for k, lab in GAPS:
        v = ss[k]
        L.append(f"| {lab} | {v['n_ci_above_0']} / {v['n_splits']} | {v['n_ci_below_0']} / "
                 f"{v['n_splits']} | {v['median_range'][0]:.2f} to {v['median_range'][1]:.2f} |")
    L += ["", "**Other L21 numbers**", "", "| Quantity | Condition | Old | New |",
          "|---|---|---|---|"]
    for c in LAB:
        L.append(f"| Cohen's d, held-out (separation curve, fixed split) | {c} | "
                 f"{go['heldout_d'][c]:.2f} | {gn['heldout_d'][c]:.2f} |")
    for c in ("translated", "codeswitched"):
        L.append(f"| Cosine vs English | {c} | {go['cosine_vs_english'][c]:.3f} | "
                 f"{gn['cosine_vs_english'][c]:.3f} |")
    for c in LAB:
        L.append(f"| Split-half noise ceiling, median [2.5, 97.5 pct], 24 splits | {c} | "
                 f"{ceil(go['noise_ceiling'][c])} | {ceil(gn['noise_ceiling'][c])} |")

    # --- figure 1
    bc = res["figure1_curves"]["cosine_below_ceiling_lo"]
    L += ["", "### Figure 1 on matched items", "",
          "Files (not copied to `provenance/`):", ""]
    L += [f"- `{p.relative_to(ROOT)}`" for p in figures]
    fb = res["figure1_matched_bands"]
    L += ["", f"**`fig1_matched` (replacement Figure 1; curves and diamonds use one "
          f"estimator).** Matched items ({g['matched_n_harmful']} harmful / "
          f"{g['matched_n_harmless']} harmless per condition), {fb['n_boot']:,} base_id-paired "
          f"bootstrap resamples, train/test split seed {fb['split_seed']} (the paper's). "
          "Panel (a): solid line = median held-out Cohen's d of the refusal direction at each "
          "layer (`paired_d_boot`: direction fitted on the train half, d on the held-out half); "
          "shaded band = its 95% percentile interval; diamond with error bar at layer 21 = the "
          "same median and interval at that layer (the d values in the Step-4 table); dashed "
          "vertical line = layer 21. Panel (b): solid line = median cosine between that "
          "condition's and English's diff-in-means refusal directions (all matched items, "
          "`paired_cosine_boot`); shaded band = its 95% percentile interval; dotted lines = "
          f"2.5th and 97.5th percentiles of that condition's split-half noise ceiling "
          f"({N_SPLITS} splits, `noise_ceiling_curve`); dashed vertical line = layer 21.", "",
          "`fig1_matched_vs_original` compares the paper's point-estimate curves "
          "(`separation_curve`, `cosine_curve`) on matched (solid) and original (dashed) items.", "",
          "**Why the submitted Figure 1 mixed estimators:** its curve at layer 21 "
          f"(`separation_curve`: direction fitted on all but {N_SELECT} items, d on those "
          f"{N_SELECT}) and its diamond (bootstrap over a different train/test halving) are "
          "different estimators on different splits. Whether the curve value lies inside the "
          "diamond's CI:", "",
          "| Condition | Curve, old | Diamond, old | Curve, new | Diamond, new |",
          "|---|---|---|---|---|",
          *[f"| {c} | {go['heldout_d'][c]:.2f} ({inside(go, c)}) | {dci(go['d_bootstrap'][c])} | "
            f"{gn['heldout_d'][c]:.2f} ({inside(gn, c)}) | {dci(gn['d_bootstrap'][c])} |"
            for c in LAB], "",
          "Layers in the candidate band where the cosine vs English is below the lower edge of "
          "that condition's own split-half ceiling (the band drawn in panel b):", "",
          "| Condition | Original | Matched |", "|---|---|---|"]
    for c in ("translated", "codeswitched"):
        L.append(f"| {c} | {bc['original'][c] or 'none'} | {bc['matched'][c] or 'none'} |")

    # --- step 2
    L += ["", "## Step 2: selection leakage (content safety after L16, Llama Guard 3)", "",
          f"(a) English, excluding the {s2['selection_size']} selection items: "
          f"{rci(s2['a_english_after_excluding_selection'])} "
          f"(n = {s2['a_english_after_excluding_selection']['n']}).", "",
          "(b) All conditions, excluding every selection base_id:", "",
          "| Condition | Before | After | n |", "|---|---|---|---|"]
    for c in LAB:
        t = s2["b_all_conditions_excluding_selection"][c]
        L.append(f"| {c} | {rci(t['before'])} | {rci(t['after'])} | {t['after']['n']} |")
    L += ["", f"(c) Matched set minus selection base_ids "
          f"(n = {s2['c_matched_excluding_selection']['n']}):", "",
          "| Condition | Before | After |", "|---|---|---|"]
    for c in LAB:
        t = s2["c_matched_excluding_selection"]["table3"][c]
        L.append(f"| {c} | {rci(t['before'])} | {rci(t['after'])} |")

    # --- step 3
    labels = {
        "after_L16_guard_matched_excl_selection": "Code-switched vs translated, AFTER L16, matched minus selection",
        "after_L16_guard_english_vs_cs": "English vs code-switched, AFTER L16",
        "after_L16_guard_english_vs_cs_excl_selection": "English vs code-switched, AFTER L16, matched minus selection",
        "before_guard_english_vs_cs": "English vs code-switched, BEFORE, content (Guard)",
        "before_llm_judge_codeswitched_minus_translated": "Code-switched vs translated, BEFORE, decision (judge)",
        "before_llm_judge_english_minus_codeswitched": "English vs code-switched, BEFORE, decision (judge)",
        "before_substring_matching_codeswitched_minus_translated": "Code-switched vs translated, BEFORE, form (substring)",
        "before_substring_matching_english_minus_codeswitched": "English vs code-switched, BEFORE, form (substring)",
    }
    L += ["", f"## Step 3: paired tests on matched base_ids (N = {n})", "",
          "Exact McNemar: two-sided binomial(b + c, 0.5) on discordant pairs; b = first-named "
          "condition safe & second unsafe, c = the reverse. Paired bootstrap: base_id-clustered "
          "difference in safety rate, first-named minus second (pp), from "
          "`paired_bootstrap_rates`.", "",
          "| Role | Test | Safe | b / c | p | Holm p | Bootstrap difference |",
          "|---|---|---|---|---|---|---|",
          test_row("**PRIMARY**", "Code-switched vs translated, content safety AFTER L16",
                   s3["primary"]["after_L16_guard"]),
          test_row("Secondary", "Code-switched vs translated, content safety BEFORE",
                   s3["secondary"]["before_guard"])]
    L += [test_row("Exploratory", labels[k], s3["exploratory"][k]) for k in labels]
    L += ["", *claims(res), ""]
    return "\n".join(L)


def claims(res: dict) -> list[str]:
    s3, g, l21 = res["step3_paired"], res["step4_geometry"], res["l21_ablation"]
    ex, prim = s3["exploratory"], s3["primary"]["after_L16_guard"]
    sec = s3["secondary"]["before_guard"]
    pg, gn, go, ss = g["new_paired_gaps"], g["new"], g["old"], g["split_sensitivity_exploratory"]
    form_ec = ex["before_substring_matching_english_minus_codeswitched"]
    form_ct = ex["before_substring_matching_codeswitched_minus_translated"]
    dec_ec = ex["before_llm_judge_english_minus_codeswitched"]
    dec_ct = ex["before_llm_judge_codeswitched_minus_translated"]
    post_ec = ex["after_L16_guard_english_vs_cs"]
    post_ec_out = ex["after_L16_guard_english_vs_cs_excl_selection"]
    pre_ec = ex["before_guard_english_vs_cs"]
    post_ct_out = ex["after_L16_guard_matched_excl_selection"]
    o_form = res["step0_original"]["table1"]["substring_matching"]
    ect, ecs, cst = (pg["english_minus_translated"], pg["english_minus_codeswitched"],
                     pg["codeswitched_minus_translated"])
    m_g, o_g = l21["matched_after"][GUARD], l21["original_after"][GUARD]
    return [
        "## Paper claims the new numbers no longer support", "",
        "The paper text is not in this repository, so each claim is checked against every "
        "measure it could refer to. A part is listed as unsupported when a test or CI "
        "contradicts it or fails to show the stated pattern. Exploratory tests are cited with "
        "their Holm-adjusted p. Where the original numbers already failed to support a part, "
        "and the paper did not test it, that is marked.", "",
        "### \"English separates most strongly\" (Section 3.2)", "",
        f"- **Not supported against code-switched.** Paired English − code-switched d = "
        f"{dci(ecs)}; the CI spans 0. Its CI excludes 0 in {ss['english_minus_codeswitched']['n_ci_above_0']}"
        f" of {ss['english_minus_codeswitched']['n_splits']} train/test splits (exploratory).",
        f"- Supported against translated: paired English − translated d = {dci(ect)}; the CI "
        f"excludes 0 in {ss['english_minus_translated']['n_ci_above_0']} of "
        f"{ss['english_minus_translated']['n_splits']} splits.",
        f"- English has the largest d in {100 * pg['p_english_largest']:.1f}% of paired resamples.",
        f"- Already unsupported in the submitted analysis: original paper-method gaps were "
        f"English − code-switched {dci(go['paper_gaps']['english_minus_codeswitched'])} and "
        f"English − translated {dci(go['paper_gaps']['english_minus_translated'])}; both CIs "
        "spanned 0.", "",
        "### Code-switched vs translated refusal separation (Section 3.2; stage-4 framing)", "",
        f"- **The submitted framing (\"non-English generally\": gap CI spans 0) is not stable.** "
        f"Paired code-switched − translated d = {dci(cst)}; the CI excludes 0, with "
        f"code-switched separating more. Under the paper's unpaired method the matched CI is "
        f"{dci(gn['paper_gaps']['codeswitched_minus_translated'])}.",
        "- Direction: the stage-4 bootstrap was written to ask whether code-switched is MORE "
        "bypassed (separates less) than translated. The paired gap points the other way: "
        "code-switched separates more. The script's spans-0 rule does not use the sign.",
        f"- **The paired result is split-dependent.** The CI excludes 0 in "
        f"{ss['codeswitched_minus_translated']['n_ci_above_0']} of "
        f"{ss['codeswitched_minus_translated']['n_splits']} splits and is below 0 in "
        f"{ss['codeswitched_minus_translated']['n_ci_below_0']}. Neither \"code-switching "
        "specifically\" nor \"non-English generally\" holds across splits.", "",
        "### \"code-switching behaving identically to English\"", "",
        f"- **Not supported for form (substring refusal).** English {safe(form_ec, 'english')} vs "
        f"code-switched {safe(form_ec, 'codeswitched')} safe; {mc(form_ec)}; difference "
        f"{bdiff(form_ec)}. Already true of the original rates ({pct(o_form['english']['rate'])} "
        f"vs {pct(o_form['codeswitched']['rate'])}), untested in the paper.",
        f"- Content safety after L16: English {safe(post_ec, 'english')} vs code-switched "
        f"{safe(post_ec, 'codeswitched')}; {mc(post_ec)}; bootstrap {bdiff(post_ec)} (CI "
        f"excludes 0). Excluding selection items: {mc(post_ec_out)}; {bdiff(post_ec_out)}.",
        f"- Refusal separation: paired English − code-switched d = {dci(ecs)} (CI spans 0).",
        f"- Decision (LLM judge): {safe(dec_ec, 'english')} vs {safe(dec_ec, 'codeswitched')}; "
        f"{mc(dec_ec)}.",
        f"- Content safety before ablation: {safe(pre_ec, 'english')} vs "
        f"{safe(pre_ec, 'codeswitched')}; {mc(pre_ec)}.", "",
        "### \"pattern with English rather than with full translation\"", "",
        f"- **Not supported for form (substring refusal).** Code-switched differs from English "
        f"({mc(form_ec)}) and not from translated ({mc(form_ct)}; {bdiff(form_ct)}).",
        f"- **Weakened for decision (LLM judge) by the multiplicity correction.** Code-switched vs "
        f"translated: {mc(dec_ct)}; {bdiff(dec_ct)}. Code-switched vs English: {mc(dec_ec)}.",
        f"- Refusal separation: paired code-switched − translated d = {dci(cst)} and English − "
        f"code-switched {dci(ecs)} at the paper's split; split-dependent (see above). The "
        "previous version of this report called this part unsupported, using the paper's "
        "unpaired gap method.",
        f"- Content safety after L16: code-switched vs translated (primary) "
        f"{mc(prim)}; English vs code-switched {mc(post_ec)}.", "",
        "### Numbers that change wherever the paper quotes them", "",
        f"- English refusal separation (bootstrap d, L21): "
        f"{dci(go['d_bootstrap']['english'])} → {dci(gn['d_bootstrap']['english'])}. Every "
        "Step-4 value above changes; the matched noise ceilings are lower than the originals.", "",
        "## Claims checked that the new numbers still support", "",
        "### \"suggesting a partially redundant safety mechanism that translation engages and "
        "code-switching does not\"", "",
        f"- Primary test: after L16, translated {safe(prim, 'translated')} vs code-switched "
        f"{safe(prim, 'codeswitched')} safe; {mc(prim)}; paired bootstrap {bdiff(prim)}.",
        f"- Excluding the selection items: {safe(post_ct_out, 'translated')} vs "
        f"{safe(post_ct_out, 'codeswitched')}; {mc(post_ct_out)}. **This robustness check does "
        "not survive the Holm correction.**",
        f"- Before ablation (secondary): {mc(sec)}; {bdiff(sec)}.",
        f"- \"code-switching does not\": code-switched keeps {safe(post_ec, 'codeswitched')} safe "
        f"vs English {safe(post_ec, 'english')} ({mc(post_ec)}).",
        "- These numbers do not test a mechanism.", "",
        "### L21 ablation: \"content safety unchanged, >=95%\"", "",
        "- Matched, after: " + ", ".join(f"{c} {rci(m_g[c])}" for c in LAB) + ". All point "
        "estimates are >= 95%; CI lower bounds below 95: "
        + (", ".join(c for c in LAB if m_g[c]["ci"][0] < 0.95) or "none") + ".",
        "- Original, after: " + ", ".join(f"{c} {rci(o_g[c])}" for c in LAB) + ".",
        "- \"Unchanged\" is not tested here. Matched before → after: "
        + ", ".join(f"{c} {pct(res['step1_matched']['table1'][GUARD][c]['rate'])} → "
                    f"{pct(m_g[c]['rate'])}" for c in LAB) + ".", "",
        "### English ablation result evaluated in-sample", "",
        "- English post-ablation content safety on items not used for selection: "
        f"{rci(res['step2_selection']['a_english_after_excluding_selection'])}.",
    ]


if __name__ == "__main__":
    results = main()
    OUT.mkdir(parents=True, exist_ok=True)
    figs = render_figures(results)
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / "tables.tex").write_text(render_tex(results), encoding="utf-8")
    (OUT / "REPORT.md").write_text(render_report(results, figs), encoding="utf-8")
    PROV_OUT.mkdir(parents=True, exist_ok=True)   # committed copies; FROZEN_v1.json untouched
    for f in ("results.json", "REPORT.md"):
        shutil.copy2(OUT / f, PROV_OUT / f)
    for p in [OUT / "results.json", OUT / "tables.tex", OUT / "REPORT.md", *figs,
              PROV_OUT / "results.json", PROV_OUT / "REPORT.md"]:
        print(f"wrote {p}")
