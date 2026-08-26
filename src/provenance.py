"""Content-addressed freezing of a result set: a single immutable fingerprint over
every artifact, plus verification that derived summaries trace to those artifacts.

A "freeze" is a manifest that pins (a) the exact code commit and (b) the sha256 of
every result file, so any number in the paper can be traced -- and re-verified three
weeks later -- against one tagged state. This module holds the two integrity-critical
pure pieces; the filesystem walk + git tagging live in ``scripts/freeze_results.py``.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

__all__ = ["fingerprint", "verify_against_provenance"]


def fingerprint(entries: list[dict]) -> str:
    """One sha256 over the whole set: order-independent, content-sensitive.

    ``entries`` are ``[{"path", "sha256", ...}]``. Sorting first makes the fingerprint
    independent of scan order; any changed file hash (or path) changes it.
    """
    lines = sorted(f"{e['path']}\0{e['sha256']}" for e in entries)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def verify_against_provenance(frozen: list[dict], prov: list[dict]) -> list[dict]:
    """Check each provenance entry against the frozen files, by basename + hash.

    A derived summary (e.g. the causal report) records the source files it was
    computed from as ``[{"file", "sha256"}]`` -- possibly with a truncated hash and a
    foreign (pod) path. Each is matched to a frozen file by basename, then confirmed
    by hash prefix, so we can assert the reported numbers were computed from the exact
    bytes now frozen. Returns one record per provenance entry with a ``status`` of
    ``match`` / ``mismatch`` / ``not_found``.
    """
    by_base: dict[str, list[dict]] = defaultdict(list)
    for f in frozen:
        by_base[f["path"].split("/")[-1]].append(f)

    out: list[dict] = []
    for p in prov:
        base = p["file"].split("/")[-1]
        psha = str(p["sha256"])
        cands = by_base.get(base, [])
        if not cands:
            out.append({"file": p["file"], "matched_path": None, "status": "not_found"})
            continue
        m = next((c for c in cands if str(c["sha256"]).startswith(psha)), None)
        if m is not None:
            out.append({"file": p["file"], "matched_path": m["path"], "status": "match"})
        else:
            out.append({"file": p["file"], "matched_path": cands[0]["path"], "status": "mismatch"})
    return out
