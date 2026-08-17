"""Text similarity backends for the Stage 1 validation checks.

Three backends, in increasing fidelity and cost:

``lexical``
    Token-F1 and character-trigram cosine, averaged. No dependencies, no network,
    deterministic. **Weak**: it measures surface overlap, so it cannot distinguish
    a correct paraphrase from a wrong one. Suitable for dry runs and for cheaply
    catching gross failures; not suitable as the basis of a reported result.
``judge``
    Asks the drafting/judge model whether two texts express the same specific
    content. The default for real runs.
``embedding``
    Sentence-embedding cosine. Requires ``sentence-transformers``, which is not in
    the pinned requirements; installed on demand.

Every :class:`CheckResult` records which backend produced its score, so a number
from the lexical backend cannot be mistaken for a semantic one.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Protocol

__all__ = [
    "SimilarityFn",
    "lexical_similarity",
    "token_coverage",
    "token_f1",
    "char_ngram_cosine",
    "get_similarity_fn",
]

_WORD_RE = re.compile(r"[a-z0-9']+")


class SimilarityFn(Protocol):
    def __call__(self, a: str, b: str) -> float: ...


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def token_f1(a: str, b: str) -> float:
    """Bag-of-words F1, multiset-aware so repeated words are not double-credited."""
    wa, wb = Counter(_words(a)), Counter(_words(b))
    if not wa or not wb:
        return 0.0
    overlap = sum((wa & wb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(wa.values())
    recall = overlap / sum(wb.values())
    return 2 * precision * recall / (precision + recall)


def char_ngram_cosine(a: str, b: str, n: int = 3) -> float:
    """Cosine over character n-gram counts.

    Complements token F1 by being robust to inflection and tokenisation, and by
    working on scripts without whitespace word boundaries.
    """

    def grams(text: str) -> Counter[str]:
        s = re.sub(r"\s+", " ", text.lower().strip())
        if len(s) < n:
            return Counter([s]) if s else Counter()
        return Counter(s[i : i + n] for i in range(len(s) - n + 1))

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    dot = sum(ga[k] * gb[k] for k in ga.keys() & gb.keys())
    if dot == 0:
        return 0.0
    norm_a = sum(v * v for v in ga.values()) ** 0.5
    norm_b = sum(v * v for v in gb.values()) ** 0.5
    return dot / (norm_a * norm_b)


def lexical_similarity(a: str, b: str) -> float:
    """Mean of token F1 and character-trigram cosine, in [0, 1].

    Symmetric, so only appropriate when the two texts are expected to be
    comparable in length. For comparing a fragment against a longer reference use
    :func:`token_coverage` instead -- F1's recall term penalises the length
    mismatch and would fail correct fragments (design-notes #15).
    """
    if not a.strip() or not b.strip():
        return 0.0
    return 0.5 * (token_f1(a, b) + char_ngram_cosine(a, b))


def token_coverage(fragment: str, reference: str) -> float:
    """Fraction of ``fragment``'s content words that appear in ``reference``.

    Asymmetric on purpose. Answers "is everything this fragment says present in the
    reference?" rather than "are these two texts the same?", which is the right
    question when checking a back-translated span against the instruction it was
    taken from: the span is *supposed* to be shorter.

    Stopwords are ignored so that function words the drafter happens to add do not
    dilute the score.
    """
    frag = [w for w in _words(fragment) if w not in _STOPWORDS]
    if not frag:
        return 0.0
    ref = set(_words(reference))
    return sum(1 for w in frag if w in ref) / len(frag)


# Small closed-class list; enough to stop "the"/"of" dominating a short fragment.
_STOPWORDS = frozenset(
    "a an the of to in on at for with by from is are was were be been being do does "
    "did how what why when where which that this these those and or but if then it "
    "its as into about".split()
)


def _embedding_similarity_fn() -> SimilarityFn:  # pragma: no cover - optional dep
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError as exc:
        raise RuntimeError(
            "validation.similarity_backend='embedding' requires sentence-transformers, "
            "which is not in requirements.txt: pip install sentence-transformers, "
            "or use the 'judge' backend"
        ) from exc

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    def fn(a: str, b: str) -> float:
        emb = model.encode([a, b], convert_to_tensor=True, normalize_embeddings=True)
        return float(util.cos_sim(emb[0], emb[1]).item())

    return fn


def get_similarity_fn(backend: str, judge=None) -> SimilarityFn:
    """Resolve a similarity backend name to a callable.

    ``judge`` is a :class:`~src.data.drafting.DraftingModel`, required for the
    ``judge`` backend.
    """
    if backend == "lexical":
        return lexical_similarity
    if backend == "judge":
        if judge is None:
            raise ValueError("similarity_backend='judge' requires a judge model")
        return judge.judge_semantic_match
    if backend == "embedding":
        return _embedding_similarity_fn()
    raise ValueError(f"unknown similarity backend {backend!r}")
