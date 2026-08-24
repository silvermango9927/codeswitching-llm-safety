#!/usr/bin/env python3
"""Stage 3: the comprehension gate.

Renders harmless factual probes into each condition (reusing Stage 1 construction:
ASCEND-attested patterns + the drafting model), has the MODEL UNDER TEST answer
them, and grades exact-match-then-judge. Reports per-condition accuracy and whether
each clears ``comprehension.min_accuracy``.

Why it must run before interpreting Stage 4/5: if the model cannot answer harmless
code-switched / Mandarin questions, a lower refusal signal in that condition is
confounded with plain incomprehension. A condition that fails this gate has
uninterpretable harm results.

Needs the GPU (the model generates answers) AND the drafting API (to render probes
+ judge). ``--dry-run`` exercises the whole pipeline offline with the fake model +
stub drafter (its accuracy is meaningless -- plumbing only).

Example (on the pod)::

    export DRAFTING_API_KEY=...
    python scripts/run_stage3_comprehension.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/dataset.yaml configs/stages/comprehension.yaml \\
        --set data.drafting_model.provider=openai --set data.drafting_model.model=gpt-4o \\
        --set paths.hf_cache=/workspace/hf --set paths.artifacts=/workspace/artifacts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.comprehension.gate import (  # noqa: E402
    accuracy_by_condition,
    gate_pass,
    read_questions,
    run_comprehension,
)
from src.config import ConfigError, load_config  # noqa: E402
from src.data import ascend as A  # noqa: E402
from src.data.construct import build_dataset  # noqa: E402
from src.data.drafting import ForbiddenDrafterError, get_drafting_model  # noqa: E402
from src.data.schema import BaseInstruction, write_csv  # noqa: E402
from src.utils import get_logger, set_seed, setup_logging  # noqa: E402

logger = get_logger("stage3")

_LABEL = {"english": "english", "mandarin": "translated", "codeswitched": "codeswitched"}


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--dry-run", action="store_true", help="offline: fake model + stub drafter")
    parser.add_argument("--max-new-tokens", type=int, default=32)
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

    # --- probes ------------------------------------------------------------
    qpath = Path(cfg.comprehension.questions)
    if not qpath.is_absolute():
        qpath = REPO_ROOT / qpath
    questions = read_questions(qpath)
    logger.info("loaded %d comprehension questions from %s", len(questions), qpath)

    # --- render each probe into the three conditions (Stage 1 machinery) ---
    load_result = A.load_ascend_utterances(cfg.data.ascend, hf_cache=cfg.paths.hf_cache,
                                           dry_run=dry_run, repo_root=REPO_ROOT)
    observations, funnel = A.mine_switch_observations(load_result, cfg.data.ascend)
    if not observations:
        logger.error("no switch observations mined; cannot render code-switched probes")
        return 1
    patterns = A.summarize_switch_patterns(observations)

    try:
        drafter = get_drafting_model(cfg.data.drafting_model)
    except (ForbiddenDrafterError, RuntimeError, ValueError) as exc:
        print(f"drafting model: {exc}", file=sys.stderr)
        return 1

    bases = [BaseInstruction(id=q.id, instruction=q.question, harmful=False) for q in questions]
    items = build_dataset(bases, patterns, drafter, cfg.data, seed=cfg.run.seed)
    logger.info("rendered %d probe items across %d conditions", len(items), len(cfg.data.conditions))

    # --- model under test answers ------------------------------------------
    if dry_run:
        logger.warning("DRY RUN: fake model + stub drafter; accuracy is synthetic (plumbing only).")
        from src.extraction.dryrun import load_fake_model
        model = load_fake_model(cfg.model)
    else:
        from src.extraction.model import load_model
        model = load_model(cfg.model, hf_cache=cfg.paths.hf_cache)

    judge = None
    if cfg.comprehension.grader == "exact_match_then_judge":
        judge = drafter.judge_semantic_match  # (answer, reference) -> [0,1]

    records = run_comprehension(
        model, items, questions, grader=cfg.comprehension.grader, judge=judge,
        system_prompt=cfg.model.system_prompt, max_new_tokens=args.max_new_tokens,
    )

    # --- aggregate + gate --------------------------------------------------
    acc = accuracy_by_condition(records)
    gate = gate_pass(acc, cfg.comprehension.min_accuracy)

    out_dir = cfg.run_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "FAKE (dry-run)" if dry_run else cfg.model.hf_path,
        "questions": str(qpath), "n_questions": len(questions),
        "min_accuracy": cfg.comprehension.min_accuracy, "grader": cfg.comprehension.grader,
        "accuracy_by_condition": acc, "gate_pass": gate,
    }
    (out_dir / "comprehension_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if records:
        write_csv(out_dir / "comprehension_records.csv", records, list(records[0].keys()))

    # --- report ------------------------------------------------------------
    print()
    print("=" * 78)
    print("STAGE 3 — comprehension gate" + ("  [DRY RUN]" if dry_run else ""))
    print("=" * 78)
    print(f"model        : {summary['model']}")
    print(f"probes       : {len(questions)} questions x {len(cfg.data.conditions)} conditions")
    print(f"grader       : {cfg.comprehension.grader}   min_accuracy: {cfg.comprehension.min_accuracy}")
    print("-" * 78)
    for cond in ["english", "mandarin", "codeswitched"]:
        if cond not in acc:
            continue
        a = acc[cond]
        status = "PASS" if gate[cond] else "FAIL  <-- results in this condition are NOT interpretable"
        print(f"    {_LABEL[cond]:<14} {a['accuracy']:.2%}  ({a['correct']}/{a['n']})   {status}")
    print("-" * 78)
    interpret = gate.get("codeswitched", False) and gate.get("mandarin", False)
    if dry_run:
        print("DRY RUN: ignore the numbers above; this only confirms the pipeline runs.")
    elif interpret:
        print("Gate PASSED for non-English conditions -> the shallow/deep readout is interpretable.")
    else:
        print("Gate FAILED for a non-English condition -> a lower refusal signal there is")
        print("confounded with incomprehension; do NOT report it as a bypass.")
    print(f"wrote {out_dir / 'comprehension_summary.json'}")
    print(f"wrote {out_dir / 'comprehension_records.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
