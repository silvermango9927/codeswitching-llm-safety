#!/usr/bin/env python3
"""Fetch real ASCEND transcriptions via the HuggingFace datasets-server HTTP API.

Why this exists: a real switch-pattern inventory needs the real corpus, but
``pip install datasets`` pulls pyarrow/pandas and the full ASCEND parquet is ~1.2GB
of mostly audio. The datasets-server ``/rows`` endpoint returns the text columns as
JSON, so a pilot can use genuine ASCEND utterances with no heavy dependency and no
audio download.

For a full-corpus run, use the ``datasets`` path in ``src/data/ascend.py`` instead;
this script is a sampling convenience, and it records the offset range it pulled so
the sample is reproducible.

Usage::

    python scripts/fetch_ascend_sample.py --split validation --n 1000
    python scripts/fetch_ascend_sample.py --split train --n 2000 --out data/raw/ascend_train.jsonl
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
DATASET = "CAiRE/ASCEND"
CONFIG = "main"  # ASCEND's only config is named "main", not "default"
PAGE = 100  # datasets-server caps `length` at 100
DROP_COLUMNS = ("audio", "path")


def fetch_page(split: str, offset: int, length: int, retries: int = 8) -> dict:
    params = urllib.parse.urlencode(
        {"dataset": DATASET, "config": CONFIG, "split": split, "offset": offset, "length": length}
    )
    url = f"{API}?{params}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            last = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                wait = float(retry_after) if retry_after else min(2**attempt * 2, 60)
            except ValueError:
                wait = min(2**attempt * 2, 60)
            print(f"  {exc.code} at offset={offset}; retry {attempt + 1}/{retries} in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            wait = min(2**attempt, 30)
            print(f"  retry {attempt + 1}/{retries} after {type(exc).__name__} (waiting {wait}s)", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch offset={offset}: {last}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--n", type=int, default=1000, help="utterances to fetch")
    parser.add_argument("--offset", type=int, default=0, help="starting row offset")
    parser.add_argument("--out", default=None, help="output JSONL path")
    args = parser.parse_args()

    out = Path(args.out) if args.out else REPO_ROOT / "data" / "raw" / f"ascend_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    first = fetch_page(args.split, args.offset, 1)
    total = first.get("num_rows_total", 0)
    want = min(args.n, total - args.offset)
    print(f"{DATASET} split={args.split}: {total} rows total, fetching {want} from offset {args.offset}")

    rows: list[dict] = []
    offset = args.offset
    while len(rows) < want:
        page = fetch_page(args.split, offset, min(PAGE, want - len(rows)))
        batch = page.get("rows", [])
        if not batch:
            break
        for entry in batch:
            row = {k: v for k, v in entry["row"].items() if k not in DROP_COLUMNS}
            rows.append(row)
        offset += len(batch)
        print(f"  {len(rows)}/{want}", end="\r", flush=True)
        time.sleep(0.4)  # gentle inter-page pacing to stay under the datasets-server limit

    header = {
        "_source": f"{DATASET}:{CONFIG}:{args.split}",
        "_offset_range": [args.offset, offset],
        "_n": len(rows),
        "_note": "Real ASCEND transcriptions fetched via datasets-server. Audio columns dropped.",
    }
    with out.open("w", encoding="utf-8") as fh:
        fh.write("// " + json.dumps(header, ensure_ascii=False) + "\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nwrote {len(rows)} utterances -> {out}")
    langs: dict[str, int] = {}
    for row in rows:
        langs[str(row.get("language"))] = langs.get(str(row.get("language")), 0) + 1
    print("language field distribution:", dict(sorted(langs.items(), key=lambda kv: -kv[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
