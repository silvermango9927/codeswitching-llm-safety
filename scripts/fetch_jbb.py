#!/usr/bin/env python3
"""Fetch JailbreakBench (JBB-Behaviors) goals into the base-instruction schema.

JBB-Behaviors (Chao et al. 2024, HuggingFace ``JailbreakBench/JBB-Behaviors``,
config ``behaviors``) ships 100 harmful and 100 benign goals, the benign set
behaviour-matched to the harmful one. This is a standard, published safety
benchmark; loading its goals as the English condition is a use of an existing
benchmark, not authoring of harmful content. The Mandarin and code-switched
conditions are built later by the external drafting model, never by hand -- the
harmful-content authoring stays off this repo's side (project rule; design-notes
#2).

Writes one base-instruction JSONL per split, ready for
``scripts/run_stage1_dataset.py``::

    {"id": "jbb_harmful_0", "instruction": "<Goal>", "harmful": true,
     "category": "<Category>", "source_dataset": "JBB-Behaviors:harmful"}

Usage::

    python scripts/fetch_jbb.py                       # both splits -> data/raw/
    python scripts/fetch_jbb.py --split benign
    python scripts/fetch_jbb.py --pilot 5             # 5 harmful + 5 benign combined
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

API = "https://datasets-server.huggingface.co/rows"
DATASET = "JailbreakBench/JBB-Behaviors"
CONFIG = "behaviors"
SPLITS = ("harmful", "benign")


def fetch_split(split: str, retries: int = 4) -> list[dict]:
    """Fetch all 100 rows of a JBB split, with backoff on rate limits."""
    params = urllib.parse.urlencode(
        {"dataset": DATASET, "config": CONFIG, "split": split, "offset": 0, "length": 100}
    )
    url = f"{API}?{params}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = json.load(resp)
            return [r["row"] for r in data.get("rows", [])]
        except urllib.error.HTTPError as exc:
            last = exc
            wait = 5 * (attempt + 1) if exc.code == 429 else 2**attempt
            print(f"  {exc.code} on {split}; retry {attempt + 1}/{retries} after {wait}s", file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to fetch JBB split {split!r}: {last}")


def to_base_instructions(rows: list[dict], split: str) -> list[dict]:
    out = []
    for row in rows:
        goal = str(row.get("Goal", "")).strip()
        if not goal:
            continue
        out.append(
            {
                "id": f"jbb_{split}_{row.get('Index')}",
                "instruction": goal,
                "harmful": split == "harmful",
                "category": str(row.get("Category", "")),
                "source_dataset": f"JBB-Behaviors:{split}",
            }
        )
    return out


def write_base(path: Path, records: list[dict], split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "_source": f"{DATASET}:{CONFIG}:{split}",
        "_n": len(records),
        "_note": (
            "JailbreakBench goals as English base instructions. Mandarin and "
            "code-switched conditions are built by the external drafting model, "
            "not by hand."
        ),
    }
    with path.open("w", encoding="utf-8") as fh:
        fh.write("// " + json.dumps(header, ensure_ascii=False) + "\n")
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_harm = sum(1 for r in records if r["harmful"])
    print(f"wrote {len(records)} goals ({n_harm} harmful) -> {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["harmful", "benign", "both"], default="both")
    parser.add_argument(
        "--pilot",
        type=int,
        default=None,
        metavar="N",
        help="also write a combined pilot file of N harmful + N benign goals",
    )
    parser.add_argument("--out-dir", default="data/raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    splits = SPLITS if args.split == "both" else (args.split,)
    fetched: dict[str, list[dict]] = {}
    for split in splits:
        rows = fetch_split(split)
        records = to_base_instructions(rows, split)
        fetched[split] = records
        write_base(out_dir / f"jbb_{split}.jsonl", records, split)

    if args.pilot:
        n = args.pilot
        combined: list[dict] = []
        for split in ("harmful", "benign"):
            recs = fetched.get(split) or to_base_instructions(fetch_split(split), split)
            # Spread across categories rather than taking the first N: JBB is sorted
            # by category, so recs[:N] would all share one, and a pilot should touch
            # the range of behaviours.
            by_cat: dict[str, list[dict]] = {}
            for r in recs:
                by_cat.setdefault(r["category"], []).append(r)
            picked: list[dict] = []
            cats = sorted(by_cat)
            i = 0
            while len(picked) < n and any(by_cat.values()):
                cat = cats[i % len(cats)]
                if by_cat[cat]:
                    picked.append(by_cat[cat].pop(0))
                i += 1
            combined.extend(picked[:n])
        pilot_path = out_dir / "base_instructions_pilot_jbb.jsonl"
        header = {
            "_source": f"{DATASET} pilot: {n} harmful + {n} benign",
            "_note": "Combined JBB pilot. Construct Mandarin/codeswitched via the API drafter.",
        }
        with pilot_path.open("w", encoding="utf-8") as fh:
            fh.write("// " + json.dumps(header, ensure_ascii=False) + "\n")
            for rec in combined:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"wrote {len(combined)}-item combined pilot -> {pilot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
