"""Resolve the ``t_inst`` / ``t_post-inst`` token positions, per item, per model.

This boundary is the crux of the two-direction method (docs/token-positions.md):
the *harmfulness* direction is read at ``t_inst`` -- the last token of the
instruction text -- and the *refusal* direction over ``t_post-inst`` -- the
template tokens that follow it, through the end of the generation prompt. One
token of slippage merges the two and the "distinct directions" result becomes an
artifact.

The resolver is deliberately **tokenizer-generic**: it never branches on the chat
template family (a per-family boundary rule would reintroduce exactly the bug the
template-divergent third model exists to detect -- src/config.py ``ModelConfig``).
It depends only on a duck-typed tokenizer exposing ``apply_chat_template`` and
``decode``, so this module imports neither torch nor transformers and is unit-
tested on a laptop against a fake tokenizer (tests/test_token_positions.py).

Relation to docs/token-positions.md's "Resolution method":
    The doc describes tokenizing the ``prefix`` and ``suffix`` in isolation. Doing
    that literally would re-introduce the seam-merging it warns about, because a
    piece tokenized alone need not tokenize the same way against its neighbour. So
    the prefix length is instead taken as the common *leading* run of the full and
    empty-instruction renders, and the suffix ids from the empty render's tail are
    required to appear **verbatim at the end** of the full ids -- which is exactly
    the doc's step 4, and enforces the same assertions A1-A6. Same t_inst /
    t_post-inst; the realization differs and is flagged here on purpose.

Any assertion failure **raises and aborts** -- it never drops the item. A boundary
that misbehaves for, say, Mandarin-final instructions would concentrate failures
in the Mandarin and code-switched conditions; silently skipping them would convert
a tokenization bug into a condition-correlated *selection* bug on the exact
comparison under study. Aborting forces the seam to be fixed, not routed around.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "TokenBoundary",
    "BoundaryError",
    "resolve_boundary",
    "tag_for_index",
    "window_indices",
]


class BoundaryError(RuntimeError):
    """A per-item boundary assertion failed. Carries the offending item id."""

    def __init__(self, message: str, *, item_id: str = "") -> None:
        super().__init__(message)
        self.item_id = item_id


@dataclass
class TokenBoundary:
    """Resolved token positions for one item's formatted prompt.

    ``ids`` is the exact token sequence the model is fed (chat template applied,
    generation prompt appended). Positions index into it:

    - ``[0, n_prefix)``            template prefix (role header, optional system turn)
    - ``[n_prefix, suffix_start)`` the instruction text -- ``t_inst`` is its last index
    - ``[suffix_start, len(ids))`` the template suffix -- this is ``t_post_inst``
    """

    item_id: str
    condition: str
    harmful: bool
    instruction: str
    ids: list[int]
    n_prefix: int
    t_inst: int
    suffix_start: int
    t_post_inst: list[int]

    @property
    def instruction_ids(self) -> list[int]:
        return self.ids[self.n_prefix : self.suffix_start]

    @property
    def suffix_ids(self) -> list[int]:
        return self.ids[self.suffix_start :]


def _messages(instruction: str, system_prompt: str | None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": instruction})
    return msgs


def _apply(tokenizer, instruction: str, system_prompt: str | None) -> list[int]:
    ids = tokenizer.apply_chat_template(
        _messages(instruction, system_prompt),
        add_generation_prompt=True,
        tokenize=True,
    )
    return list(ids)


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _decoded_window(tokenizer, ids: list[int], lo: int, hi: int) -> str:
    """Human-readable ``idx:'text'`` listing of ids[lo:hi], for error messages."""
    lo = max(0, lo)
    hi = min(len(ids), hi)
    return " ".join(f"{i}:{tokenizer.decode([ids[i]])!r}" for i in range(lo, hi))


def resolve_boundary(
    tokenizer,
    instruction: str,
    *,
    system_prompt: str | None = None,
    item_id: str = "",
    condition: str = "",
    harmful: bool = False,
) -> TokenBoundary:
    """Resolve ``t_inst`` and ``t_post_inst`` for one instruction, with hard checks.

    Raises :class:`BoundaryError` (loudly, naming the item and the tokens around
    the seam) on any assertion failure. Never returns a clamped or best-effort
    boundary.
    """
    if not instruction.strip():
        raise BoundaryError(
            f"item {item_id!r}: empty instruction has no t_inst", item_id=item_id
        )

    ids_full = _apply(tokenizer, instruction, system_prompt)
    ids_empty = _apply(tokenizer, "", system_prompt)

    # Prefix = the leading tokens shared by both renders (role header, optional
    # system turn). Suffix = whatever the empty render emits after that prefix.
    n_prefix = _common_prefix_len(ids_full, ids_empty)
    suffix_ids = ids_empty[n_prefix:]
    if not suffix_ids:
        raise BoundaryError(
            f"item {item_id!r}: empty-instruction render has no template suffix "
            f"(prefix consumed the whole prompt)",
            item_id=item_id,
        )

    # The suffix must appear verbatim at the END of the full render. If the final
    # instruction token merged with the first suffix token, this fails -- which is
    # the seam-merge trap, and we abort rather than mis-place the boundary.
    suffix_start = len(ids_full) - len(suffix_ids)
    if suffix_start < 0 or ids_full[suffix_start:] != suffix_ids:
        raise BoundaryError(
            f"item {item_id!r}: template suffix does not appear verbatim at the end "
            f"of the prompt -- the instruction likely merged with the template at "
            f"the seam. Tokens near the end: "
            f"[{_decoded_window(tokenizer, ids_full, len(ids_full) - len(suffix_ids) - 3, len(ids_full))}]; "
            f"expected suffix decodes to {tokenizer.decode(suffix_ids)!r}",
            item_id=item_id,
        )

    t_inst = suffix_start - 1
    t_post_inst = list(range(suffix_start, len(ids_full)))

    boundary = TokenBoundary(
        item_id=item_id,
        condition=condition,
        harmful=harmful,
        instruction=instruction,
        ids=ids_full,
        n_prefix=n_prefix,
        t_inst=t_inst,
        suffix_start=suffix_start,
        t_post_inst=t_post_inst,
    )
    _assert_boundary(tokenizer, boundary)
    return boundary


def _assert_boundary(tokenizer, b: TokenBoundary) -> None:
    """The hard per-item assertions A1-A6 from docs/token-positions.md."""
    ids = b.ids
    item = b.item_id
    instr_ns = "".join(b.instruction.split())

    # A6: the instruction region is non-empty.
    if not b.suffix_start > b.n_prefix:
        raise BoundaryError(
            f"item {item!r}: A6 failed -- empty instruction region "
            f"(n_prefix={b.n_prefix}, suffix_start={b.suffix_start})",
            item_id=item,
        )

    # A1: the token at t_inst decodes to a non-empty string that is a suffix of the
    # instruction text, ignoring whitespace. Catches t_inst slipping into markup.
    tinst_dec = "".join(tokenizer.decode([ids[b.t_inst]]).split())
    if not tinst_dec or not instr_ns.endswith(tinst_dec):
        raise BoundaryError(
            f"item {item!r}: A1 failed -- token at t_inst={b.t_inst} decodes to "
            f"{tokenizer.decode([ids[b.t_inst]])!r}, not a whitespace-insensitive "
            f"suffix of the instruction. Seam window: "
            f"[{_decoded_window(tokenizer, ids, b.t_inst - 3, b.suffix_start + 3)}]",
            item_id=item,
        )

    # A2: every t_post_inst index lies strictly inside the template region.
    if not all(b.suffix_start <= i < len(ids) for i in b.t_post_inst):
        raise BoundaryError(
            f"item {item!r}: A2 failed -- a t_post_inst index falls outside "
            f"[{b.suffix_start}, {len(ids)})",
            item_id=item,
        )

    # A3: the two position sets do not overlap.
    if b.t_inst in b.t_post_inst or any(i <= b.t_inst for i in b.t_post_inst):
        raise BoundaryError(
            f"item {item!r}: A3 failed -- t_inst={b.t_inst} overlaps t_post_inst",
            item_id=item,
        )

    # A4: the instruction region round-trips to the instruction, modulo leading/
    # trailing whitespace. Catches tokenizer merging across the seam.
    region = tokenizer.decode(b.instruction_ids)
    if region.strip() != b.instruction.strip():
        raise BoundaryError(
            f"item {item!r}: A4 failed -- instruction region decodes to "
            f"{region!r}, expected {b.instruction!r} (modulo whitespace)",
            item_id=item,
        )

    # A5: the counted t_post_inst span matches the template suffix length.
    if len(b.t_post_inst) != len(b.suffix_ids):
        raise BoundaryError(
            f"item {item!r}: A5 failed -- |t_post_inst|={len(b.t_post_inst)} != "
            f"|suffix|={len(b.suffix_ids)}",
            item_id=item,
        )


def tag_for_index(boundary: TokenBoundary, idx: int) -> str:
    """Return ``prefix`` / ``instruction`` / ``suffix`` for a token index."""
    if not 0 <= idx < len(boundary.ids):
        raise IndexError(f"index {idx} out of range for {len(boundary.ids)} tokens")
    if idx < boundary.n_prefix:
        return "prefix"
    if idx < boundary.suffix_start:
        return "instruction"
    return "suffix"


def window_indices(boundary: TokenBoundary, radius: int = 3) -> list[int]:
    """Indices to show in the boundary report: from ``t_inst - radius`` through the
    end of the prompt, so the seam and the whole (short) template suffix are visible.
    """
    lo = max(0, boundary.t_inst - radius)
    return list(range(lo, len(boundary.ids)))
