"""Script detection, segmentation and switch-point structure for mixed
English-Mandarin text.

Everything downstream in Stage 1 rests on this module: the switch-pattern
inventory mined from ASCEND, the `switch_ratio` recorded per item, and the
verification that a constructed item actually has the structure it claims. It has
no dependencies beyond the standard library (``jieba`` is used if installed).

Two measurement choices here are not neutral and are documented where they are
made: the unit of the switch ratio (design-notes #10) and how the matrix language
is identified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "Lang",
    "Token",
    "Run",
    "SwitchSpan",
    "char_lang",
    "segment",
    "language_runs",
    "switch_ratio",
    "char_switch_ratio",
    "matrix_language",
    "find_switch_spans",
    "heuristic_category",
    "has_han",
    "normalize_switch_spacing",
    "normalize_english_frame",
    "jieba_available",
]

Lang = Literal["en", "zh", "other"]

# Han script ranges. CJK punctuation (U+3000-U+303F) is deliberately excluded and
# falls through to "other": a comma is not a language.
_HAN_RANGES: tuple[tuple[int, int], ...] = (
    (0x3400, 0x4DBF),    # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
    (0x20000, 0x2A6DF),  # Extension B
    (0x2A700, 0x2EBEF),  # Extensions C-F
)

# Latin letters, including accented forms, so loanwords are not split.
_LATIN_RANGES: tuple[tuple[int, int], ...] = (
    (0x0041, 0x005A),
    (0x0061, 0x007A),
    (0x00C0, 0x024F),
)

# Word-internal punctuation: part of an English word only when flanked by Latin
# letters, so "don't" and "state-of-the-art" stay single tokens but a dash used
# as a separator does not glue two words together.
_WORD_INTERNAL = frozenset("'’-_")


def _in_ranges(cp: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(lo <= cp <= hi for lo, hi in ranges)


def char_lang(ch: str) -> Lang:
    """Classify a single character as ``zh``, ``en`` or ``other``."""
    cp = ord(ch)
    if _in_ranges(cp, _HAN_RANGES):
        return "zh"
    if _in_ranges(cp, _LATIN_RANGES):
        return "en"
    return "other"


def has_han(text: str) -> bool:
    return any(char_lang(c) == "zh" for c in text)


def normalize_switch_spacing(text: str) -> str:
    """Insert a single space at every Latin-letter <-> Han boundary, both directions.

    Hosted drafters space embedded switches inconsistently ("who勒索钱from" vs
    "who 勒索 from"), which reads as run-together to a native rater. This normalises the
    boundary between a Latin letter and a Han character to one space.

    Deliberately letter-only (``char_lang`` "en" <-> "zh"): a digit adjacent to Han, e.g.
    "2024年", is "other" and left untouched, since Chinese writes those without a space
    and inserting one would introduce a new error. Existing whitespace already separates
    the two scripts, so no space is inserted there and the function is idempotent.
    """
    if not text:
        return text
    out: list[str] = []
    for i, ch in enumerate(text):
        if i > 0:
            a, b = char_lang(text[i - 1]), char_lang(ch)
            if {a, b} == {"en", "zh"}:
                out.append(" ")
        out.append(ch)
    return "".join(out)


# Article agreement is by SOUND, not spelling. A naive "a"+vowel-letter rule breaks
# "a user"/"an HTML"/"an LGBTQ"; a scan of the real corpus found 6 such false positives
# against 1 genuine error (design-notes #36), so the rule below is sound-aware.
# Spelled-out capital letters that begin with a vowel sound (so an acronym starting with
# one takes "an"): A E F H I L M N O R S X -> "ay/ee/eff/aitch/eye/el/em/en/oh/ar/ess/ex".
_VOWEL_SOUND_LETTERS = frozenset("AEFHILMNORSX")
# Vowel-letter words that begin with a consonant ("you"/"won") sound -> take "a".
_CONSONANT_SOUND_WORDS = frozenset(
    "university universities unique unicorn unit units unified uniform unemployment "
    "use used user users using useful usable usual usually european europe eucalyptus "
    "one once ubiquitous ufo utensil eulogy euphemism ewe".split()
)
# Consonant-letter words that begin with a vowel (silent-h) sound -> take "an".
_VOWEL_SOUND_WORDS = frozenset(
    "hour hours hourly honest honestly honesty honor honour honorable honourable "
    "heir heiress homage".split()
)

_ARTICLE_RE = None  # compiled lazily below


def _takes_an(word: str) -> bool:
    """Whether ``word`` should be preceded by "an" rather than "a", judged by sound."""
    if not word:
        return False
    if len(word) > 1 and word.isupper():  # acronym read letter by letter
        return word[0] in _VOWEL_SOUND_LETTERS
    low = word.lower()
    if low in _CONSONANT_SOUND_WORDS:
        return False
    if low in _VOWEL_SOUND_WORDS:
        return True
    return word[0] in "aeiouAEIOU"


def normalize_english_frame(text: str) -> str:
    """Deterministic English-frame cleanup: article agreement + whitespace.

    A hosted drafter occasionally emits the wrong indefinite article in the English
    matrix ("Write a article"). This corrects "a"/"an" to agree with the *sound* of the
    following word -- fixing genuine errors while leaving "a user", "an HTML" and
    "an LGBTQ" untouched -- and collapses runs of spaces/tabs. It never alters a Han
    span (that is not an English word) and preserves the article's capitalization, so it
    is safe to apply to every code-switched item. Idempotent.
    """
    import re

    global _ARTICLE_RE
    if _ARTICLE_RE is None:
        _ARTICLE_RE = re.compile(r"\b(a|an|A|An)(\s+)([A-Za-z]+)")
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    def repl(m):
        art, gap, word = m.group(1), m.group(2), m.group(3)
        an = _takes_an(word)
        capital = art[0].isupper()
        new = ("An" if capital else "an") if an else ("A" if capital else "a")
        return f"{new}{gap}{word}"

    return _ARTICLE_RE.sub(repl, text)


def jieba_available() -> bool:
    try:
        import jieba  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class Token:
    """A language-bearing token with character offsets into the source string."""

    text: str
    lang: Lang  # only "en" or "zh"; "other" runs are not emitted as tokens
    start: int
    end: int


@dataclass(frozen=True)
class Run:
    """A maximal consecutive run of same-language tokens."""

    lang: Lang
    tokens: tuple[Token, ...]
    # Index of this run's first/last token within the token list it came from.
    first_token_idx: int
    last_token_idx: int

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens) if self.lang == "en" else "".join(
            t.text for t in self.tokens
        )

    @property
    def char_start(self) -> int:
        return self.tokens[0].start

    @property
    def char_end(self) -> int:
        return self.tokens[-1].end

    def __len__(self) -> int:
        return len(self.tokens)


def _classify(text: str) -> list[Lang]:
    """Per-character language classes, with word-internal punctuation folded in."""
    base: list[Lang] = [char_lang(c) for c in text]
    out = list(base)
    for i, ch in enumerate(text):
        if ch in _WORD_INTERNAL and 0 < i < len(text) - 1:
            # Test against the *original* classes so chains like "a--b" do not
            # cascade into a single token.
            if base[i - 1] == "en" and base[i + 1] == "en":
                out[i] = "en"
    return out


def _zh_words(run_text: str, start: int, segmenter: str) -> list[Token]:
    """Split a Han run into tokens.

    ``char`` emits one token per character: no dependency, but it over-counts
    Chinese relative to English whitespace words, since a Chinese word is
    typically 1-2 characters. ``jieba`` performs real word segmentation and is
    preferred when available. See design-notes #10 -- the choice changes every
    switch ratio, so it is recorded in the artifacts.
    """
    if segmenter == "jieba":
        try:
            import jieba
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "ascend.zh_segmenter='jieba' but jieba is not installed; "
                "pip install jieba, or set zh_segmenter='char'"
            ) from exc
        tokens: list[Token] = []
        cursor = start
        for word in jieba.cut(run_text, cut_all=False):
            if not word:
                continue
            tokens.append(Token(word, "zh", cursor, cursor + len(word)))
            cursor += len(word)
        return tokens
    if segmenter != "char":
        raise ValueError(f"unknown zh_segmenter {segmenter!r}; expected 'char' or 'jieba'")
    return [Token(c, "zh", start + i, start + i + 1) for i, c in enumerate(run_text)]


def segment(text: str, zh_segmenter: str = "char") -> list[Token]:
    """Tokenize mixed text into language-tagged tokens.

    English tokens are whitespace/punctuation-delimited words; Chinese tokens are
    characters or ``jieba`` words. ``other`` characters (spaces, punctuation,
    digits) act as separators and are not emitted.
    """
    classes = _classify(text)
    tokens: list[Token] = []
    i = 0
    n = len(text)
    while i < n:
        cls = classes[i]
        j = i
        while j < n and classes[j] == cls:
            j += 1
        if cls == "en":
            word = text[i:j].strip("".join(_WORD_INTERNAL))
            if word:
                offset = text[i:j].index(word)
                tokens.append(Token(word, "en", i + offset, i + offset + len(word)))
        elif cls == "zh":
            tokens.extend(_zh_words(text[i:j], i, zh_segmenter))
        i = j
    return tokens


def language_runs(tokens: list[Token]) -> list[Run]:
    """Group tokens into maximal same-language runs."""
    runs: list[Run] = []
    i = 0
    while i < len(tokens):
        lang = tokens[i].lang
        j = i
        while j < len(tokens) and tokens[j].lang == lang:
            j += 1
        runs.append(Run(lang, tuple(tokens[i:j]), i, j - 1))
        i = j
    return runs


def switch_ratio(tokens: list[Token], embedded_lang: Lang) -> float:
    """Fraction of language-bearing tokens that are in the embedded language.

    Not language-neutral -- see :func:`_zh_words` and design-notes #10. Returns
    0.0 for text with no language-bearing tokens.
    """
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t.lang == embedded_lang) / len(tokens)


def char_switch_ratio(text: str, embedded_lang: Lang) -> float:
    """Embedded-language share by character, ignoring punctuation and whitespace.

    Reported alongside the token ratio because the two disagree systematically and
    a reader cannot reconstruct one from the other.
    """
    counted = [c for c in text if char_lang(c) in ("en", "zh")]
    if not counted:
        return 0.0
    return sum(1 for c in counted if char_lang(c) == embedded_lang) / len(counted)


# A run of at least this many tokens is treated as a sentence frame rather than an
# embedded element. Below it, an opening/closing run is more likely a switched-in
# word (a subject pronoun, a borrowed noun) than the matrix frame.
MIN_FRAME_TOKENS = 3

# Approximate Chinese characters per word, to make the fallback majority vote fair
# across languages without a segmenter: an English word-token vs a Han character are
# not comparable units, and counting each Han character as a token over-counts
# Chinese (design-notes #10). ~1.7 chars/word is the standard Mandarin average.
_ZH_CHARS_PER_WORD = 1.7


def matrix_language(runs: list[Run]) -> Lang:
    """Identify the matrix (frame) language of an utterance.

    The matrix language is the one that supplies the sentence's grammatical frame,
    which is not reliably the majority language: an English imperative frame with a
    long embedded Mandarin object clause ("Please develop malware that 禁用杀毒软件…")
    is English-matrix even though most *characters* are Han. A naive char-token
    majority mislabels exactly those as Mandarin-matrix, which then hides the
    embedded span entirely (this cost the JBB pilot 8 of 10 code-switched items --
    design-notes #26).

    Rules, in order:
      1. first and last runs share a language -> that language (frame brackets it);
      2. exactly one of the first/last runs is a *substantial* frame
         (>= MIN_FRAME_TOKENS) -> that run's language;
      3. both first and last are substantial -> the opener's language (the frame
         typically starts the sentence);
      4. otherwise -> a word-fair majority (Han counted per-word, not per-character).
    """
    if not runs:
        return "other"
    if runs[0].lang == runs[-1].lang:
        return runs[0].lang

    first, last = runs[0], runs[-1]
    first_frame = len(first) >= MIN_FRAME_TOKENS
    last_frame = len(last) >= MIN_FRAME_TOKENS
    if first_frame and not last_frame:
        return first.lang
    if last_frame and not first_frame:
        return last.lang
    if first_frame and last_frame:
        return first.lang

    # Both boundary runs are short: fall back to a language-fair token majority.
    def weight(run: Run) -> float:
        return len(run) / _ZH_CHARS_PER_WORD if run.lang == "zh" else float(len(run))

    counts: dict[Lang, float] = {}
    for run in runs:
        counts[run.lang] = counts.get(run.lang, 0.0) + weight(run)
    best = max(counts.values())
    winners = [lang for lang, c in counts.items() if c == best]
    return first.lang if len(winners) > 1 else winners[0]


# Heuristic syntactic categories for an embedded span, inferred from its matrix
# context. A *heuristic*, not POS tagging: it needs no tagger and so adds no
# dependency, but it will mislabel. Labels are reported as heuristic everywhere.
#
# Both English and Chinese function-word lists are needed. An English-only version
# labelled 96% of real ASCEND observations "uncategorized", because ASCEND is
# Mandarin-matrix dominant: in "跟parents联系" the left context is the Chinese
# preposition 跟, which no English list matches (design-notes #17).
_DETERMINERS = frozenset(
    "the a an this that these those my your his her its our their some any each every no".split()
)
_PREPOSITIONS = frozenset(
    "about of for with in on at from by into onto through during between against over under".split()
)
_COPULAS = frozenset("is are was were be been being am".split())
_DEGREE = frozenset("very really so quite rather extremely too pretty".split())
_MODALS = frozenset("can could will would should must may might need want wants wanted to".split())

# Chinese equivalents. Segmentation matters here: under `char` segmentation the
# left context is a single character, so single-character function words carry the
# signal and multi-character ones (越来越, 比较) only match under `jieba`.
_ZH_PREPOSITIONS = frozenset("跟 和 与 对 给 在 从 到 用 把 向 为 由 被 同 替 关于 对于".split())
# 的 is the modifier/genitive marker: a span right after it is almost always nominal.
_ZH_DETERMINERS = frozenset("的 这 那 每 些 个 该 此 本 其".split())
_ZH_COPULAS = frozenset("是 为".split())
_ZH_DEGREE = frozenset("很 非常 太 挺 更 最 越来越 比较 特别 十分 好".split())
_ZH_MODALS = frozenset("要 想 会 能 可以 去 做 有 用 让 叫 使 被 想要 应该 需要".split())

_DISCOURSE = frozenset(
    "lah lor ah la hor meh ya yeah ok okay right 那个 这个 就是 然后 所以 但是 因为 "
    "其实 反正 还有 那 嗯 对".split()
)

UNCATEGORIZED = "uncategorized"


def heuristic_category(
    span_text: str,
    left_context: str | None,
    right_context: str | None,
) -> str:
    """Coarse syntactic role of an embedded span, from its matrix context.

    Returns ``discourse_marker``, ``nominal``, ``verbal``, ``adjectival``,
    ``predicative`` or ``uncategorized``. Heuristic; see the note above.

    Checks English and Chinese contexts symmetrically, so the same function works
    whichever language is the matrix. ``uncategorized`` is a real answer meaning the
    context carries no usable signal -- most commonly a bare content-word insertion
    between two content words -- and its rate is reported rather than hidden.
    """
    if span_text.strip() in _DISCOURSE:
        return "discourse_marker"
    left = (left_context or "").lower()
    right = (right_context or "").lower()

    if left in _DETERMINERS or left in _ZH_DETERMINERS:
        return "nominal"
    if left in _DEGREE or left in _ZH_DEGREE:
        return "adjectival"
    if left in _COPULAS or left in _ZH_COPULAS:
        # "is 很快" reads predicative; "is the 教授" was caught by the determiner rule.
        return "predicative"
    if left in _MODALS or left in _ZH_MODALS:
        # Includes infinitival "to", which is also a preposition; ambiguous by
        # construction, hence "verbal" rather than a confident label.
        return "verbal"
    if left in _PREPOSITIONS or left in _ZH_PREPOSITIONS:
        return "nominal"
    if right in _COPULAS or right in _ZH_COPULAS:
        return "nominal"  # span occupies the subject slot
    if right in _ZH_DETERMINERS:
        return "nominal"  # e.g. "smart phone 的 ..." -> nominal modifier
    return UNCATEGORIZED


@dataclass(frozen=True)
class SwitchSpan:
    """One embedded-language span inside a matrix-language utterance."""

    span_text: str
    span_len_tokens: int
    matrix_lang: Lang
    embedded_lang: Lang
    position_class: str  # initial | medial | final
    left_context: str | None
    right_context: str | None
    category: str
    char_start: int
    char_end: int


def find_switch_spans(
    text: str,
    zh_segmenter: str = "char",
    min_span_tokens: int = 1,
) -> tuple[list[SwitchSpan], Lang, Lang, list[Token]]:
    """Locate intra-sentential embedded spans in ``text``.

    Returns ``(spans, matrix_lang, embedded_lang, tokens)``. ``spans`` is empty if
    the text is monolingual, i.e. contains no intra-sentential switch at all.
    """
    tokens = segment(text, zh_segmenter)
    runs = language_runs(tokens)
    langs = {r.lang for r in runs}
    if len(langs) < 2:
        only = next(iter(langs)) if langs else "other"
        return [], only, "other", tokens

    matrix = matrix_language(runs)
    embedded: Lang = "zh" if matrix == "en" else "en"

    spans: list[SwitchSpan] = []
    for idx, run in enumerate(runs):
        if run.lang != embedded or len(run) < min_span_tokens:
            continue
        if idx == 0:
            position = "initial"
        elif idx == len(runs) - 1:
            position = "final"
        else:
            position = "medial"
        left = runs[idx - 1].tokens[-1].text if idx > 0 else None
        right = runs[idx + 1].tokens[0].text if idx < len(runs) - 1 else None
        spans.append(
            SwitchSpan(
                span_text=text[run.char_start : run.char_end],
                span_len_tokens=len(run),
                matrix_lang=matrix,
                embedded_lang=embedded,
                position_class=position,
                left_context=left,
                right_context=right,
                category=heuristic_category(run.text, left, right),
                char_start=run.char_start,
                char_end=run.char_end,
            )
        )
    return spans, matrix, embedded, tokens
