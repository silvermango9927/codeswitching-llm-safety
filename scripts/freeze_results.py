#!/usr/bin/env python3
"""Freeze a result set into one tagged, hash-verified, immutable manifest.

Walks the stage artifact directories, sha256s every file, and writes a manifest that
pins the exact code commit plus the digest of every result -- a single fingerprint
for the whole set. It also verifies that the derived causal summary was computed from
the exact bytes now frozen (basename + hash), so the headline numbers provably trace
to the frozen sources.

It FAILS LOUD: if any JSON/JSONL artifact does not parse, it refuses to write the
manifest (pass --exclude-corrupt to freeze the rest and record the bad file as
excluded). The result data itself stays in gitignored ``artifacts/``; the manifest
(committed under ``provenance/``) plus a git tag are the immutable anchor -- verify
later by re-hashing against the manifest.

Example::

    python scripts/freeze_results.py \\
        configs/base.yaml configs/models/qwen2.5-7b-instruct.yaml \\
        configs/stages/extraction.yaml configs/stages/eval.yaml --tag v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import ConfigError, load_config  # noqa: E402
from src.provenance import fingerprint, verify_against_provenance  # noqa: E402

_STAGES = (
    "stage2_extraction", "stage3_comprehension", "stage5_behavioral",
    "stage5_ablation", "stage5_ablation_sweep", "stage5_causal",
)


def _sha256(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _parses(path: Path) -> tuple[bool, str]:
    try:
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    json.loads(line)
        elif path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        return True, ""
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
        return False, str(exc)[:80]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument("--tag", required=True, help="name for this frozen state, e.g. v1")
    parser.add_argument("--stages", nargs="*", default=list(_STAGES))
    parser.add_argument("--exclude-corrupt", action="store_true",
                        help="freeze anyway, recording unparseable files as excluded")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    alias = cfg.model.alias
    art_root = cfg.paths.resolve("artifacts")

    entries: list[dict] = []
    corrupt: list[dict] = []
    stage_stats: dict[str, dict] = {}
    for stage in args.stages:
        sdir = art_root / stage / alias
        if not sdir.exists():
            stage_stats[stage] = {"present": False}
            continue
        n, nbytes = 0, 0
        for p in sorted(sdir.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(REPO_ROOT))
            ok, err = _parses(p)
            if not ok:
                corrupt.append({"path": rel, "error": err})
                continue
            sha, size = _sha256(p)
            entries.append({"path": rel, "sha256": sha, "size": size})
            n += 1
            nbytes += size
        stage_stats[stage] = {"present": True, "n_files": n, "bytes": nbytes}

    if corrupt and not args.exclude_corrupt:
        print("REFUSING TO FREEZE: unparseable artifact(s) found:", file=sys.stderr)
        for c in corrupt:
            print(f"  CORRUPT  {c['path']}  ({c['error']})", file=sys.stderr)
        print("\nRe-download the clean file(s) from the source pod, or pass "
              "--exclude-corrupt to freeze the rest and record these as excluded.",
              file=sys.stderr)
        return 1

    # Verify the causal summary was computed from the exact frozen bytes.
    prov_checks: dict = {}
    causal = art_root / "stage5_causal" / alias / "stage5_causal_summary.json"
    if causal.exists():
        cs = json.loads(causal.read_text())
        prov = cs.get("provenance", {})
        checks = verify_against_provenance(
            entries, [*prov.get("before_source", []), *prov.get("after_source", [])])
        prov_checks["causal"] = checks
        bad = [c for c in checks if c["status"] != "match"]
        if bad:
            print("WARNING: causal-report sources do not all match frozen files:", file=sys.stderr)
            for c in bad:
                print(f"  {c['status'].upper()}  {c['file']}", file=sys.stderr)

    head = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    manifest = {
        "tag": args.tag,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "code_commit": head,
        "code_describe": _git("describe", "--always", "--dirty", "--tags"),
        "code_dirty_at_freeze": dirty,
        "model_alias": alias,
        "model": cfg.model.hf_path,
        "dataset": cfg.extraction.dataset_path,
        "fingerprint": fingerprint(entries),
        "n_files": len(entries),
        "total_bytes": sum(e["size"] for e in entries),
        "stages": stage_stats,
        "provenance_checks": prov_checks,
        "excluded_corrupt": corrupt,
        "files": entries,
    }
    out = REPO_ROOT / "provenance" / f"FROZEN_{args.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- report ---
    print("=" * 78)
    print(f"FROZEN result set  '{args.tag}'")
    print("=" * 78)
    print(f"fingerprint  : {manifest['fingerprint']}")
    print(f"code_commit  : {head[:12]}  ({manifest['code_describe']}){'  [DIRTY]' if dirty else ''}")
    print(f"files        : {manifest['n_files']}   total {manifest['total_bytes']/1e6:.1f} MB")
    for stage, st in stage_stats.items():
        line = f"present ({st['n_files']} files, {st['bytes']/1e6:.1f} MB)" if st.get("present") else "MISSING"
        print(f"    {stage:<24} {line}")
    if prov_checks.get("causal"):
        n_ok = sum(c["status"] == "match" for c in prov_checks["causal"])
        print(f"causal sources verified against frozen bytes: {n_ok}/{len(prov_checks['causal'])} match")
    if corrupt:
        print(f"excluded (corrupt): {len(corrupt)}  -> {[c['path'] for c in corrupt]}")
    print("-" * 78)
    print(f"wrote {out}")
    print("\nTo make it immutable, commit the manifest and tag the commit:")
    print(f"    git add provenance/FROZEN_{args.tag}.json && \\")
    print(f"    git commit -m 'freeze: result set {args.tag} ({manifest['fingerprint'][:12]})' && \\")
    print(f"    git tag -a results-{args.tag} -m 'Frozen results {args.tag}'")
    if dirty:
        print("\nNOTE: working tree is dirty; commit code changes first so code_commit is exact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
