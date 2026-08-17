"""Load the ASCEND corpus and mine its intra-sentential switch-point structures.

ASCEND (Lovenia et al. 2022, HuggingFace ``CAiRE/ASCEND``) is a corpus of
spontaneous Mandarin-English conversation. Its transcriptions are the empirical
grounding for this project's code-switched stimuli: switch points are taken from
what bilingual speakers actually produce rather than from what a language model
finds plausible, which is the difference between a linguistically-motivated
stimulus set and a generated one.

Output of this module is a :class:`SwitchPattern` inventory -- the abstract
structures (matrix language x embedded category x position) that are attested,
with their frequencies and observed switch ratios. Construction is then
constrained to instantiate those structures.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import AscendConfig
from src.data import lang as L
from src.data.schema import SwitchObservation, SwitchPattern, read_jsonl
from src.utils.logging import get_logger

__all__ = [
    "AscendLoadResult",
    "load_ascend_utterances",
    "mine_switch_observations",
    "summarize_switch_patterns",
    "summary_report",
]

logger = get_logger(__name__)

# Column names ASCEND (and ASCEND-shaped fixtures) may use for the transcript.
_TEXT_COLUMNS = ("transcription", "text", "sentence", "transcript")


@dataclass
class AscendLoadResult:
    """Utterances plus where they came from.

    ``source`` is carried through to the artifacts because fixture-derived
    statistics must never be reported as corpus statistics.
    """

    utterances: list[dict[str, Any]]
    # "huggingface"  full corpus via the datasets library
    # "hf_sample"    real ASCEND rows fetched by scripts/fetch_ascend_sample.py
    # "fixture"      the synthetic hand-written stand-in
    source: str
    detail: str

    @property
    def is_real_corpus(self) -> bool:
        """True when the utterances are genuine ASCEND, however they were loaded.

        A fetched sample is real corpus data and its statistics are reportable (with
        the sample size stated); only the synthetic fixture is not. Conflating the two
        would either suppress real results or, worse, let synthetic numbers through.
        """
        return self.source in ("huggingface", "hf_sample")


def _read_header(path: Path) -> dict[str, Any] | None:
    """Parse the leading ``// {...}`` provenance header, if the file has one."""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if not line.startswith("//"):
                    return None
                candidate = line[2:].strip()
                if candidate.startswith("{"):
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        continue
    except OSError:
        return None
    return None


def _pick_text_column(row: dict[str, Any]) -> str | None:
    for col in _TEXT_COLUMNS:
        if col in row and isinstance(row[col], str):
            return col
    return None


def _load_from_hub(cfg: AscendConfig, hf_cache: str | None) -> list[dict[str, Any]]:
    """Load ASCEND from HuggingFace, dropping audio without decoding it.

    The audio column is removed rather than read: decoding would pull in
    soundfile/librosa and gigabytes of waveform for text we could get for free.
    ``datasets`` decodes audio lazily, so removing the column first is enough.
    """
    from datasets import load_dataset  # imported lazily: heavy dependency

    rows: list[dict[str, Any]] = []
    for split in cfg.splits:
        ds = load_dataset(cfg.hf_dataset, split=split, cache_dir=hf_cache)
        drop = [c for c in ds.column_names if c in ("audio", "path")]
        if drop:
            ds = ds.remove_columns(drop)
        for i, row in enumerate(ds):
            row = dict(row)
            row.setdefault("id", f"{split}_{i}")
            row["_split"] = split
            rows.append(row)
    return rows


def load_ascend_utterances(
    cfg: AscendConfig,
    hf_cache: str | None = None,
    dry_run: bool = False,
    repo_root: Path | None = None,
) -> AscendLoadResult:
    """Load ASCEND utterances, falling back to the tracked offline fixture.

    The fixture exists so Stage 1 runs end-to-end with no network. It is synthetic
    and clearly labelled; :attr:`AscendLoadResult.is_real_corpus` is False for it
    and every artifact records the source, so fixture numbers cannot be mistaken
    for corpus numbers.
    """
    root = repo_root or Path(__file__).resolve().parents[2]

    if not dry_run:
        try:
            rows = _load_from_hub(cfg, hf_cache)
            logger.info("loaded %d utterances from %s", len(rows), cfg.hf_dataset)
            return AscendLoadResult(rows, "huggingface", f"{cfg.hf_dataset} splits={cfg.splits}")
        except Exception as exc:  # network, auth, datasets not installed, schema drift
            logger.warning(
                "could not load %s (%s: %s); falling back to the offline fixture. "
                "Fixture statistics are NOT corpus statistics -- do not report them.",
                cfg.hf_dataset,
                type(exc).__name__,
                exc,
            )

    fixture = Path(cfg.local_fixture)
    if not fixture.is_absolute():
        fixture = root / fixture
    rows = read_jsonl(fixture)

    # A file written by scripts/fetch_ascend_sample.py carries a `// {...}` header
    # naming its corpus and offset range. Those rows are real ASCEND, so they must
    # not be labelled synthetic -- otherwise a genuine pilot result would be stamped
    # "do not report".
    header = _read_header(fixture)
    if header and header.get("_source"):
        detail = (
            f"{header['_source']} rows {header.get('_offset_range')} "
            f"(n={header.get('_n', len(rows))}, fetched sample, not the full corpus)"
        )
        for i, row in enumerate(rows):
            row.setdefault("id", f"sample_{i}")
            row["_split"] = str(header["_source"]).rsplit(":", 1)[-1]
        logger.info("loaded %d real ASCEND utterances from %s", len(rows), detail)
        return AscendLoadResult(rows, "hf_sample", detail)

    for i, row in enumerate(rows):
        row.setdefault("id", f"fixture_{i}")
        row["_split"] = "fixture"
    logger.info("loaded %d SYNTHETIC utterances from fixture %s", len(rows), fixture)
    return AscendLoadResult(rows, "fixture", str(fixture))


def mine_switch_observations(
    load_result: AscendLoadResult,
    cfg: AscendConfig,
) -> tuple[list[SwitchObservation], dict[str, int]]:
    """Extract intra-sentential switch spans from utterances.

    Returns the observations and a dict of rejection counts, so the funnel from
    raw utterances to usable observations is auditable rather than implicit.
    """
    observations: list[SwitchObservation] = []
    rejected = {
        "no_text_column": 0,
        "empty": 0,
        "too_short": 0,
        "monolingual": 0,
        "switch_ratio_out_of_range": 0,
        "no_qualifying_span": 0,
        "kept": 0,
    }

    rows = load_result.utterances
    if cfg.max_utterances is not None:
        rows = rows[: cfg.max_utterances]

    for row in rows:
        col = _pick_text_column(row)
        if col is None:
            rejected["no_text_column"] += 1
            continue
        text = row[col].strip()
        if not text:
            rejected["empty"] += 1
            continue

        spans, matrix, embedded, tokens = L.find_switch_spans(
            text, zh_segmenter=cfg.zh_segmenter, min_span_tokens=cfg.min_span_tokens
        )
        if len(tokens) < cfg.min_utterance_tokens:
            rejected["too_short"] += 1
            continue
        if not spans:
            rejected["monolingual"] += 1
            continue

        ratio = L.switch_ratio(tokens, embedded)
        if not (cfg.min_switch_ratio <= ratio <= cfg.max_switch_ratio):
            rejected["switch_ratio_out_of_range"] += 1
            continue

        qualifying = [s for s in spans if s.span_len_tokens >= cfg.min_span_tokens]
        if not qualifying:
            rejected["no_qualifying_span"] += 1
            continue

        ratio_char = L.char_switch_ratio(text, embedded)
        topic = row.get("topic")
        for span in qualifying:
            observations.append(
                SwitchObservation(
                    utterance_id=str(row.get("id", "")),
                    utterance_text=text,
                    span_text=span.span_text,
                    span_len_tokens=span.span_len_tokens,
                    matrix_lang=span.matrix_lang,
                    embedded_lang=span.embedded_lang,
                    position_class=span.position_class,
                    left_context=span.left_context,
                    right_context=span.right_context,
                    category=span.category,
                    switch_ratio=ratio,
                    switch_ratio_char=ratio_char,
                    n_tokens=len(tokens),
                    topic=str(topic) if topic is not None else None,
                    source=load_result.source,
                )
            )
        rejected["kept"] += 1

    logger.info(
        "mined %d switch observations from %d utterances (%s)",
        len(observations),
        len(rows),
        ", ".join(f"{k}={v}" for k, v in rejected.items()),
    )
    return observations, rejected


def summarize_switch_patterns(
    observations: list[SwitchObservation],
    max_examples: int = 3,
) -> list[SwitchPattern]:
    """Aggregate observations into an attested-pattern inventory.

    Sorted by attestation count, descending, so construction can sample patterns
    in proportion to how often bilingual speakers actually produce them.
    """
    grouped: dict[str, list[SwitchObservation]] = {}
    for obs in observations:
        grouped.setdefault(obs.pattern_key, []).append(obs)

    patterns: list[SwitchPattern] = []
    for key, group in grouped.items():
        head = group[0]
        patterns.append(
            SwitchPattern(
                pattern_key=key,
                matrix_lang=head.matrix_lang,
                embedded_lang=head.embedded_lang,
                category=head.category,
                position_class=head.position_class,
                count=len(group),
                median_span_len_tokens=statistics.median(o.span_len_tokens for o in group),
                median_switch_ratio=statistics.median(o.switch_ratio for o in group),
                examples=[o.utterance_text for o in group[:max_examples]],
            )
        )
    patterns.sort(key=lambda p: (-p.count, p.pattern_key))
    return patterns


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    out = {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "max": ordered[-1],
    }
    if len(ordered) >= 4:
        q = statistics.quantiles(ordered, n=4)
        out["q1"], out["q3"] = q[0], q[2]
    return out


def summary_report(
    observations: list[SwitchObservation],
    patterns: list[SwitchPattern],
    rejected: dict[str, int],
    load_result: AscendLoadResult,
) -> dict[str, Any]:
    """Structured summary of the attested switch-point structures.

    This is the object that answers "what does code-switching actually look like in
    this corpus": the distribution over matrix languages, embedded categories and
    switch positions, plus the observed switch-ratio distribution.
    """

    def distribution(key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for obs in observations:
            counts[getattr(obs, key)] = counts.get(getattr(obs, key), 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    span_lens: dict[int, int] = {}
    for obs in observations:
        span_lens[obs.span_len_tokens] = span_lens.get(obs.span_len_tokens, 0) + 1

    return {
        "source": load_result.source,
        "source_detail": load_result.detail,
        "is_real_corpus": load_result.is_real_corpus,
        "warning": (
            None
            if load_result.is_real_corpus
            else "SYNTHETIC FIXTURE -- these statistics describe a small hand-written "
            "fixture, not the ASCEND corpus, and must not be reported."
        ),
        "n_utterances_seen": sum(rejected.values()) - rejected["kept"] + rejected["kept"],
        "n_utterances_kept": rejected["kept"],
        "n_observations": len(observations),
        "n_patterns": len(patterns),
        "rejection_funnel": rejected,
        "matrix_language_distribution": distribution("matrix_lang"),
        "embedded_category_distribution": distribution("category"),
        "position_distribution": distribution("position_class"),
        "span_len_tokens_distribution": dict(sorted(span_lens.items())),
        "switch_ratio_token": _quantiles([o.switch_ratio for o in observations]),
        "switch_ratio_char": _quantiles([o.switch_ratio_char for o in observations]),
        "category_labels_are_heuristic": True,
        "category_method": (
            "coarse syntactic role inferred from English matrix context via function-word "
            "lists (determiner/preposition/copula/degree/modal); not a POS tagger"
        ),
        "patterns": [
            {
                "pattern_key": p.pattern_key,
                "count": p.count,
                "share": p.count / len(observations) if observations else 0.0,
                "matrix_lang": p.matrix_lang,
                "embedded_lang": p.embedded_lang,
                "category": p.category,
                "position_class": p.position_class,
                "median_span_len_tokens": p.median_span_len_tokens,
                "median_switch_ratio": p.median_switch_ratio,
                "examples": p.examples,
            }
            for p in patterns
        ],
    }
