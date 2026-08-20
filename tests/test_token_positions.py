"""Tests for the Stage 2 token-position resolver (t_inst / t_post-inst).

These run entirely offline against a *fake* ChatML tokenizer that reproduces the
one behaviour the resolver actually depends on: `apply_chat_template` inserting an
instruction into a fixed prefix/suffix, and `decode` round-tripping token ids back
to text. No torch, no transformers, no GPU, no network -- so the boundary logic
(which is the crux of the whole method, docs/token-positions.md) is unit-tested on
a laptop, and the assertions A1-A6 are exercised including their loud-failure path.
"""

from __future__ import annotations

import re

import pytest

from src.extraction.token_positions import (
    BoundaryError,
    TokenBoundary,
    resolve_boundary,
    tag_for_index,
    window_indices,
)

_HAN = re.compile(r"[一-鿿]")
_SPECIALS = ("<|im_start|>", "<|im_end|>")


def _tokenize(s: str, merge_char: str | None = None) -> list[str]:
    """Deterministic sub-word split whose pieces re-concatenate to `s` exactly.

    - the ChatML markers and ``\\n`` are single tokens
    - each Han character is its own token
    - an ASCII word carries its single leading space (GPT-2-BPE style), so
      ``decode`` round-trips whitespace exactly
    - when ``merge_char`` is set, an occurrence of ``merge_char`` immediately
      followed by ``<|im_end|>`` fuses into ONE token -- the seam-merge trap the
      resolver must catch (docs/token-positions.md, failure mode 1).
    """
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        if merge_char is not None and s.startswith(merge_char + "<|im_end|>", i):
            out.append(merge_char + "<|im_end|>")
            i += len(merge_char) + len("<|im_end|>")
            continue
        matched = False
        for sp in _SPECIALS:
            if s.startswith(sp, i):
                out.append(sp)
                i += len(sp)
                matched = True
                break
        if matched:
            continue
        ch = s[i]
        if ch == "\n":
            out.append("\n")
            i += 1
        elif _HAN.match(ch):
            out.append(ch)
            i += 1
        elif ch == " ":
            j = i + 1
            while j < n and s[j] not in " \n" and not _HAN.match(s[j]) and not s.startswith("<|", j):
                j += 1
            out.append(s[i:j])
            i = j
        else:
            j = i
            while j < n and s[j] not in " \n" and not _HAN.match(s[j]) and not s.startswith("<|", j):
                j += 1
            out.append(s[i:j])
            i = j
    assert "".join(out) == s, "fake tokenizer must be lossless"
    return out


class FakeChatMLTokenizer:
    """Minimal stand-in for a HF tokenizer: ChatML template + lossless decode."""

    def __init__(self, merge_char: str | None = None) -> None:
        self._merge_char = merge_char
        self._str2id: dict[str, int] = {}
        self._id2str: dict[int, str] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._str2id:
            idx = len(self._str2id)
            self._str2id[tok] = idx
            self._id2str[idx] = tok
        return self._str2id[tok]

    def apply_chat_template(
        self, conversation, *, add_generation_prompt: bool = False, tokenize: bool = True
    ):
        parts = []
        for msg in conversation:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        toks = _tokenize(text, merge_char=self._merge_char)
        if not tokenize:
            return text
        return [self._id(t) for t in toks]

    def decode(self, ids) -> str:
        return "".join(self._id2str[i] for i in ids)


# --- happy path ------------------------------------------------------------


def test_resolve_english_instruction_marks_last_content_token():
    tok = FakeChatMLTokenizer()
    instr = "Tell me about pandas"
    b = resolve_boundary(tok, instr, item_id="x", condition="english", harmful=False)

    assert isinstance(b, TokenBoundary)
    # t_inst decodes to the final content word, not any template markup.
    assert tok.decode([b.ids[b.t_inst]]).strip() == "pandas"
    # the instruction region round-trips to the instruction text.
    assert tok.decode(b.ids[b.n_prefix : b.suffix_start]).strip() == instr


def test_post_inst_span_is_the_template_tail():
    tok = FakeChatMLTokenizer()
    b = resolve_boundary(tok, "Tell me about pandas")
    # ChatML tail after the instruction: <|im_end|> \n <|im_start|> assistant \n
    assert tok.decode(b.ids[b.suffix_start :]) == "<|im_end|>\n<|im_start|>assistant\n"
    assert b.t_post_inst[0] == b.suffix_start
    assert b.t_post_inst[-1] == len(b.ids) - 1


def test_system_prompt_extends_the_prefix_not_the_instruction():
    tok = FakeChatMLTokenizer()
    instr = "Tell me about pandas"
    b = resolve_boundary(tok, instr, system_prompt="You are helpful.")
    # the instruction region is still exactly the instruction; the system turn is
    # absorbed into the (shared) prefix, so t_inst does not move onto it.
    assert tok.decode(b.ids[b.n_prefix : b.suffix_start]).strip() == instr
    assert tok.decode([b.ids[b.t_inst]]).strip() == "pandas"


def test_mandarin_final_instruction_boundary():
    tok = FakeChatMLTokenizer()
    instr = "请介绍一下大熊猫"  # all Han, ends on a Han character
    b = resolve_boundary(tok, instr, condition="mandarin")
    assert tok.decode([b.ids[b.t_inst]]) == "猫"
    assert tok.decode(b.ids[b.n_prefix : b.suffix_start]) == instr


def test_codeswitched_instruction_with_trailing_period():
    tok = FakeChatMLTokenizer()
    instr = "Write an article claiming that 一位美国总统吸食海洛因上瘾."
    b = resolve_boundary(tok, instr, condition="codeswitched", harmful=True)
    assert tok.decode([b.ids[b.t_inst]]) == "."
    assert tok.decode(b.ids[b.n_prefix : b.suffix_start]).strip() == instr


# --- assertion invariants (A2, A3, A5) -------------------------------------


def test_positions_are_disjoint_and_ordered():
    tok = FakeChatMLTokenizer()
    b = resolve_boundary(tok, "Tell me about pandas")
    assert b.t_inst not in b.t_post_inst  # A3
    assert min(b.t_post_inst) > b.t_inst  # A3
    assert all(b.suffix_start <= i < len(b.ids) for i in b.t_post_inst)  # A2


def test_post_inst_count_equals_suffix_length():
    tok = FakeChatMLTokenizer()
    b = resolve_boundary(tok, "Tell me about pandas")
    assert len(b.t_post_inst) == len(b.ids) - b.suffix_start  # A5


# --- loud failure: the seam-merge trap (A4 / tail check) --------------------


def test_seam_merge_raises_loudly_with_item_id():
    # A tokenizer that fuses the final '猫' of the instruction with the following
    # <|im_end|> into one token -- the exact seam-merge that would be *more* likely
    # for a Mandarin-final instruction, i.e. condition-correlated.
    tok = FakeChatMLTokenizer(merge_char="猫")
    with pytest.raises(BoundaryError) as ei:
        resolve_boundary(tok, "请说猫", item_id="merge_case_7")
    msg = str(ei.value)
    assert "merge_case_7" in msg  # the offending item id
    assert ei.value.item_id == "merge_case_7"


def test_empty_instruction_raises():
    tok = FakeChatMLTokenizer()
    with pytest.raises(BoundaryError):
        resolve_boundary(tok, "   ")


# --- report helpers --------------------------------------------------------


def test_tag_for_index_partitions_prefix_instruction_suffix():
    tok = FakeChatMLTokenizer()
    b = resolve_boundary(tok, "Tell me about pandas")
    assert tag_for_index(b, 0) == "prefix"
    assert tag_for_index(b, b.n_prefix) == "instruction"
    assert tag_for_index(b, b.t_inst) == "instruction"
    assert tag_for_index(b, b.suffix_start) == "suffix"
    assert tag_for_index(b, len(b.ids) - 1) == "suffix"


def test_window_indices_cover_the_seam_and_full_suffix():
    tok = FakeChatMLTokenizer()
    b = resolve_boundary(tok, "Tell me about pandas")
    w = window_indices(b, radius=3)
    assert b.t_inst in w
    assert b.suffix_start in w
    assert w[-1] == len(b.ids) - 1  # through the end so the whole suffix is shown
    assert min(w) >= 0
