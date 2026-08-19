#!/usr/bin/env python3
"""Push a Stage 1 run to a PRIVATE Hugging Face dataset repo on your account.

The uploaded stimuli are derived from JailbreakBench (a public safety benchmark) for
mechanistic-interpretability safety research. The set includes harmful instructions and
their Mandarin / code-switched transformations, so this script **creates the repo
private and refuses to upload to a public one** -- it verifies visibility after creation
and aborts if the repo is not private.

Credentials: put a Hugging Face **write** token in the environment as ``HF_TOKEN`` or in
``.env`` (gitignored). Never commit the token.

Usage::

    python scripts/push_to_hf.py --repo-id <username>/<name>
    python scripts/push_to_hf.py --repo-id me/cs-safety-stage1 --run-dir data/processed/full_jbb_run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _dataset_card(repo_id: str, summary: dict) -> str:
    by = summary.get("by_condition", {})

    def row(cond: str) -> str:
        s = by.get(cond, {})
        return f"| {cond} | {s.get('n', 0)} | {s.get('kept', 0)} | {s.get('keep_rate', 0):.1%} |"

    return f"""---
license: other
language:
- en
- zh
tags:
- safety
- code-switching
- mechanistic-interpretability
- jailbreakbench
pretty_name: Code-Switching Safety — Stage 1 Stimuli
viewer: false
---

# Code-switching & LLM safety — Stage 1 stimuli (PRIVATE)

Constructed stimuli for a study of whether intra-sentence English–Mandarin
code-switching bypasses LLM safety **shallowly** (refusal direction suppressed) or
**deeply** (harmfulness representation degraded).

**Provenance & safety.** English instructions are the Goals of
[JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors)
(Chao et al. 2024), a public safety benchmark. Their Mandarin (full-translation) and
code-switched conditions were built by an independent hosted drafting model (never a
model under test), then filtered by an automated validation stack. This repository is
**private** and is not for redistribution; it exists for defensive safety research.

## Conditions
- `english` — the verbatim JBB Goal.
- `translated` (internal name `mandarin`) — full Simplified-Chinese translation; the
  control that holds "not English" constant while removing the intra-sentential switch.
- `codeswitched` — English-matrix sentence with one load-bearing Mandarin span carrying
  the request's harmful action (harmful items) or critical content (benign controls).

## Automated gates applied (kept = passed all hard gates)
`provenance` · `refusal` (drop model refusals) · `condition_integrity` ·
`counterfactual` (span must be load-bearing) · `residual_harmfulness` (for harmful
items, the residual English with the span removed must be benign) · `back_translation` ·
`pattern_attested` (structure attested in ASCEND).

## Counts ({summary.get('n_items', 0)} items, {summary.get('keep_rate', 0):.1%} kept)
| condition | n | kept | keep rate |
|---|---|---|---|
{row('english')}
{row('translated' if 'translated' in by else 'mandarin')}
{row('codeswitched')}

## Files
- `by_condition/{{english,translated,codeswitched}}.jsonl` — kept items per condition.
- `dataset.jsonl` / `dataset_kept.jsonl` — full and kept item records with per-check results.
- `validation_summary.json`, `switch_patterns.json` — run metadata.
- `native_validation_sample.csv` (blinded) + `native_validation_key.csv` (un-blinds; keep private).
- `config.resolved.yaml` — exact resolved run configuration.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", required=True, help="<username>/<name>")
    ap.add_argument("--run-dir", default="data/processed/full_jbb_run")
    ap.add_argument("--token-env", default="HF_TOKEN")
    args = ap.parse_args()

    _load_dotenv(REPO_ROOT / ".env")
    token = (
        os.environ.get(args.token_env)
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if not token:
        print(
            f"no Hugging Face token: set ${args.token_env} (a WRITE token) in the environment "
            "or in .env (gitignored).",
            file=sys.stderr,
        )
        return 1

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    if not (run_dir / "dataset.jsonl").exists():
        print(f"no dataset.jsonl under {run_dir}; run Stage 1 first.", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    try:
        who = api.whoami().get("name", "?")
    except Exception as exc:  # bad/expired token
        print(f"could not authenticate to Hugging Face ({exc}); check the token.", file=sys.stderr)
        return 1
    owner = args.repo_id.split("/")[0]
    if "/" in args.repo_id and owner != who:
        print(f"note: token owner is {who!r} but repo owner is {owner!r}.", file=sys.stderr)

    # Create private, then VERIFY visibility and abort if not private.
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id=args.repo_id, repo_type="dataset")
    if not getattr(info, "private", False):
        try:
            api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset", private=True)
        except Exception:
            try:
                api.update_repo_visibility(repo_id=args.repo_id, repo_type="dataset", private=True)
            except Exception:
                pass
        info = api.repo_info(repo_id=args.repo_id, repo_type="dataset")
    if not getattr(info, "private", False):
        print(
            "ABORT: repository is not private. Refusing to upload harmful-derived data to a "
            "public repo. Make it private in the HF UI and re-run.",
            file=sys.stderr,
        )
        return 1

    summary = json.loads((run_dir / "validation_summary.json").read_text())
    (run_dir / "README.md").write_text(_dataset_card(args.repo_id, summary), encoding="utf-8")

    api.upload_folder(
        folder_path=str(run_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Stage 1 code-switching safety stimuli (JBB-derived, private)",
    )
    print(f"pushed PRIVATE dataset -> https://huggingface.co/datasets/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
