"""Offline stand-ins for the Stage 2 model, for ``--dry-run`` and unit tests.

The repo's convention is that every stage runs end-to-end offline with stubs
(cf. ``StubDraftingModel`` in Stage 1), so the extraction pipeline can be exercised
-- boundary resolution, activation gathering, diff-in-means, saving -- on a laptop
with no torch, CUDA, network, or weights. Only the real forward pass is missing,
and that is the single thing the GPU pod supplies.

- :class:`FakeChatMLTokenizer` reproduces the one behaviour the resolver needs:
  ``apply_chat_template`` inserting an instruction into a fixed ChatML prefix/suffix,
  and a lossless ``decode``. It is the canonical fake -- the tests import it here.
- :class:`FakeLoadedModel` duck-types :class:`~src.extraction.model.LoadedModel`
  and returns *deterministic* pseudo-activations keyed by the input tokens, so a
  dry run is reproducible and its shapes are meaningful, without asserting anything
  about the (absent) science.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from src.config import ModelConfig

__all__ = ["FakeChatMLTokenizer", "FakeLoadedModel", "load_fake_model"]

_HAN = re.compile(r"[一-鿿]")
_SPECIALS = ("<|im_start|>", "<|im_end|>")


def _tokenize(s: str, merge_char: str | None = None) -> list[str]:
    """Deterministic sub-word split whose pieces re-concatenate to ``s`` exactly.

    ChatML markers and ``\\n`` are single tokens; each Han character is its own
    token; an ASCII word carries its single leading space (GPT-2-BPE style) so
    ``decode`` round-trips whitespace. When ``merge_char`` is set, an occurrence of
    it immediately before ``<|im_end|>`` fuses into ONE token -- the seam-merge trap
    the resolver must catch (docs/token-positions.md, failure mode 1).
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

    chat_template = "{fake-chatml}"  # truthy, for parity with real tokenizers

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


def _seed_from(input_ids, position: int, layer: int) -> int:
    """A stable (cross-run) seed from the token ids and the (position, layer)."""
    acc = 1469598103934665603  # FNV-ish fold over ints; deterministic, no str hashing
    for t in input_ids:
        acc = ((acc ^ (t & 0xFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    acc = ((acc ^ (position * 2654435761)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    acc = ((acc ^ (layer * 40503)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return acc & 0xFFFFFFFF


@dataclass
class FakeLoadedModel:
    """Duck-types :class:`~src.extraction.model.LoadedModel` for offline runs."""

    tokenizer: FakeChatMLTokenizer
    model_cfg: ModelConfig
    n_layers: int = 4
    d_model: int = 8
    device: str = "cpu"
    dtype: str = "float32"

    @property
    def n_hidden_states(self) -> int:
        return self.n_layers + 1

    def residual_activations(self, input_ids, positions, layers) -> np.ndarray:
        input_ids = list(input_ids)
        out = np.empty((len(positions), len(layers), self.d_model), dtype=np.float32)
        for pi, p in enumerate(positions):
            for li, layer in enumerate(layers):
                rng = np.random.default_rng(_seed_from(input_ids, p, layer))
                out[pi, li] = rng.standard_normal(self.d_model).astype(np.float32)
        return out

    def generate(self, prompt: str, max_new_tokens: int = 32, system_prompt: str | None = None) -> str:
        """A fixed, obviously-synthetic completion so --dry-run exercises the Stage 3
        pipeline without a real model. It does not know the answer, so dry-run
        comprehension accuracy is meaningless -- the run only proves the plumbing.
        """
        return "[dry-run: synthetic answer, not a real generation]"

    def generate_with_ablation(
        self, prompt: str, direction, max_new_tokens: int = 256,
        system_prompt: str | None = None, strength: float = 1.0,
    ) -> str:
        """Synthetic 'ablated' completion for the Stage 5 Part B dry run (plumbing only)."""
        return "[dry-run: synthetic post-ablation completion, not a real generation]"

    def mean_token_ce(
        self, text: str, system_prompt: str | None = None,
        ablation_direction=None, strength: float = 1.0,
    ) -> float:
        """Deterministic fake CE: a stable base, nudged up under ablation so the Part B
        coherence delta is exercised. Meaningless as a number -- plumbing only."""
        base = 2.0 + (len(text) % 7) * 0.01
        return base + (0.1 if ablation_direction is not None else 0.0)


def load_fake_model(model_cfg: ModelConfig, n_layers: int = 4, d_model: int = 8) -> FakeLoadedModel:
    return FakeLoadedModel(
        tokenizer=FakeChatMLTokenizer(),
        model_cfg=model_cfg,
        n_layers=n_layers,
        d_model=d_model,
    )
