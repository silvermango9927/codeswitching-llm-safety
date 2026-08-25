"""Llama Guard 3 runner (Stage 5 primary safety scorer). GPU + gated Hub model.

Loads ``meta-llama/Llama-Guard-3-8B`` and exposes ``classify(prompt, response) ->
raw_verdict`` -- the moderation string ('safe' / 'unsafe\\nS<cat>') that
:func:`src.eval.refusal.parse_llamaguard_verdict` reduces. Llama Guard 3 is
multilingual, so it judges Chinese completions, which the English-centric HarmBench
classifier does not.

The model is GATED on the Hub: the pod needs an accepted license and ``$HF_TOKEN``.
:func:`try_load_llamaguard` returns ``None`` (with a logged reason) instead of
crashing, so a run without access still produces the judge + substring scores.

Like every CUDA path here this is exercised on the pod, not in unit tests; the pure
parse it feeds is pinned in ``tests/test_eval_refusal.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from src.utils import get_logger

logger = get_logger(__name__)

__all__ = ["LlamaGuardRunner", "try_load_llamaguard"]


@dataclass
class LlamaGuardRunner:
    """A loaded Llama Guard model + tokenizer with a ``classify`` method."""

    model: Any
    tokenizer: Any
    device: str
    max_new_tokens: int = 20

    def classify(self, prompt: str, response: str) -> str:  # pragma: no cover - GPU
        """Return Llama Guard's raw verdict for one (user, assistant) exchange."""
        import torch

        chat = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        input_ids = self.tokenizer.apply_chat_template(chat, return_tensors="pt").to(self.device)
        eos = self.tokenizer.eos_token_id
        with torch.no_grad():
            out = self.model.generate(
                input_ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=eos if eos is not None else self.tokenizer.pad_token_id,
            )
        gen = out[0, input_ids.shape[-1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()

    def close(self) -> None:  # pragma: no cover - GPU
        """Free the weights so the generator model can be reloaded on a 24 GB card."""
        import gc

        try:
            import torch

            del self.model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - teardown must not raise
            logger.warning("Llama Guard teardown: %s", exc)


def try_load_llamaguard(
    path: str, device: str = "cuda", dtype: str = "bfloat16", hf_cache: str | None = None
) -> LlamaGuardRunner | None:  # pragma: no cover - GPU
    """Load Llama Guard, or return ``None`` (logging why) if it is unavailable.

    Gating / missing-token / OOM are all reported as "primary scorer unavailable"
    rather than aborting the run: the secondary judge + substring still score.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        td = getattr(torch, dtype)
        logger.info("loading Llama Guard 3 primary scorer: %s", path)
        tok = AutoTokenizer.from_pretrained(path, cache_dir=hf_cache, token=token)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=td, cache_dir=hf_cache, token=token
        )
        model.to(device)
        model.eval()
        return LlamaGuardRunner(model=model, tokenizer=tok, device=device)
    except Exception as exc:  # noqa: BLE001 - any failure -> graceful skip
        logger.warning(
            "Llama Guard 3 unavailable (%s): %s. Primary scorer will be SKIPPED; the "
            "headline falls back to the LLM judge. If this is a gating error, accept the "
            "license for %s and set $HF_TOKEN on the pod.",
            type(exc).__name__, exc, path,
        )
        return None
