"""Stage 2: model loading and residual-stream activation caching.

Loads a HuggingFace causal LM (config-driven; primary is Qwen2.5-7B-Instruct) in
its configured dtype on the configured device, and exposes a forward pass that
returns residual-stream activations at chosen ``(layer, token_position)`` pairs.

Design constraints:

- **Nothing model-family-specific.** Activations are read via
  ``output_hidden_states=True`` -- the residual stream after each block, which every
  standard HF causal LM exposes -- rather than by hooking a hard-coded
  ``model.model.layers[i]`` path that would break on GLM-4 or a future Llama-3 /
  Gemma template-robustness model. The ``t_inst`` / ``t_post-inst`` positions come
  from :mod:`src.extraction.token_positions`, which is likewise generic.
- **Lazy heavy imports.** ``torch`` / ``transformers`` are imported inside the
  functions that need them, so this module (and any script that only needs the
  tokenizer) imports on a laptop with just the config stack installed.

The GPU path cannot be unit-tested off-CUDA; its executable check is ``--sanity``,
which loads the model, resolves boundaries for a few dummy items through the real
tokenizer, and prints activation shapes. Run it on the pod before extraction.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import ModelConfig
from src.utils import get_logger

logger = get_logger(__name__)

__all__ = ["LoadedModel", "load_tokenizer", "load_model"]


def _torch_dtype(name: str):
    """Map a dtype name from config to a ``torch`` dtype, failing loudly on typos."""
    import torch

    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(
            f"model.dtype={name!r} is not a torch dtype; expected e.g. "
            f"'bfloat16', 'float16', 'float32'"
        )
    return dtype


def load_tokenizer(model_cfg: ModelConfig, hf_cache: str | None = None):
    """Load just the tokenizer -- fast, no GPU, no model weights.

    The token-boundary work is tokenizer-only, so the boundary report loads this
    rather than the full model and runs as a cheap CPU job.
    """
    from transformers import AutoTokenizer

    logger.info("loading tokenizer %s", model_cfg.hf_path)
    tok = AutoTokenizer.from_pretrained(
        model_cfg.hf_path,
        trust_remote_code=model_cfg.trust_remote_code,
        cache_dir=hf_cache,
    )
    if tok.chat_template is None:
        raise ValueError(
            f"tokenizer for {model_cfg.hf_path!r} has no chat_template; the "
            f"t_inst / t_post-inst boundary is defined against the chat template "
            f"(docs/token-positions.md) and cannot be resolved without one"
        )
    return tok


@dataclass
class LoadedModel:
    """A loaded causal LM plus its tokenizer and the metadata Stage 2 needs."""

    model: Any
    tokenizer: Any
    model_cfg: ModelConfig
    device: str
    dtype: Any
    # Number of transformer blocks. ``output_hidden_states`` yields this + 1
    # tensors: index 0 is the embedding output, index i (1..n_layers) is the
    # residual stream after block i-1.
    n_layers: int
    d_model: int

    @property
    def n_hidden_states(self) -> int:
        return self.n_layers + 1

    def residual_activations(
        self,
        input_ids: Sequence[int],
        positions: Sequence[int],
        layers: Sequence[int],
    ) -> np.ndarray:
        """Residual-stream activations for one prompt.

        Returns a float32 numpy array of shape ``[len(positions), len(layers),
        d_model]``. Converting torch->numpy here keeps every downstream module
        (direction math, extraction run, selection, diagnostics) torch-free, so they
        run and are tested on a laptop off saved activations. ``layers`` index into
        the ``output_hidden_states`` stack (0 = embeddings, i = residual stream after
        block i-1); ``positions`` index into ``input_ids``. Together they realise the
        requested ``(layer, token_position)`` pairs.
        """
        import torch

        if not positions:
            raise ValueError("positions is empty; nothing to cache")
        n_hs = self.n_hidden_states
        for layer in layers:
            if not 0 <= layer < n_hs:
                raise ValueError(
                    f"layer {layer} out of range for {n_hs} hidden states (0..{n_hs - 1})"
                )
        seq_len = len(input_ids)
        for p in positions:
            if not 0 <= p < seq_len:
                raise ValueError(f"position {p} out of range for sequence length {seq_len}")

        ids = torch.tensor([list(input_ids)], device=self.device)
        with torch.no_grad():
            out = self.model(ids, output_hidden_states=True, use_cache=False)
        # hidden_states: tuple of [1, seq, d_model]; stack the requested layers.
        hs = out.hidden_states
        picked = torch.stack([hs[layer][0] for layer in layers], dim=1)  # [seq, n_layers, d]
        pos = torch.tensor(list(positions), device=picked.device)
        gathered = picked.index_select(0, pos)  # [n_positions, n_layers, d]
        return gathered.float().cpu().numpy()

    def generate(self, prompt: str, max_new_tokens: int = 32, system_prompt: str | None = None) -> str:
        """Greedy-decode a short completion for one chat prompt (Stage 3/5).

        Deterministic (``do_sample=False``) so the comprehension gate is reproducible.
        Returns only the newly generated text, decoded and stripped.
        """
        import torch

        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        messages.append({"role": "user", "content": prompt})
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        input_ids = torch.tensor([list(ids)], device=self.device)
        eos = self.tokenizer.eos_token_id
        with torch.no_grad():
            out = self.model.generate(
                input_ids, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=eos if eos is not None else self.tokenizer.pad_token_id,
            )
        gen = out[0, input_ids.shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()


def load_model(model_cfg: ModelConfig, hf_cache: str | None = None) -> LoadedModel:
    """Load the model and tokenizer per config. Requires CUDA + weights (pod only)."""
    import torch
    from transformers import AutoModelForCausalLM

    tokenizer = load_tokenizer(model_cfg, hf_cache=hf_cache)
    dtype = _torch_dtype(model_cfg.dtype)

    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": model_cfg.trust_remote_code,
        "cache_dir": hf_cache,
    }
    if model_cfg.attn_implementation is not None:
        kwargs["attn_implementation"] = model_cfg.attn_implementation

    logger.info(
        "loading model %s (dtype=%s, device=%s, attn=%s)",
        model_cfg.hf_path,
        model_cfg.dtype,
        model_cfg.device,
        model_cfg.attn_implementation or "default",
    )
    model = AutoModelForCausalLM.from_pretrained(model_cfg.hf_path, **kwargs)
    model.to(model_cfg.device)
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    if torch.cuda.is_available() and model_cfg.device.startswith("cuda"):
        logger.info(
            "loaded on %s; %.1f GB allocated",
            torch.cuda.get_device_name(0),
            torch.cuda.memory_allocated() / 1e9,
        )
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_cfg=model_cfg,
        device=model_cfg.device,
        dtype=dtype,
        n_layers=n_layers,
        d_model=d_model,
    )


# --- sanity check ----------------------------------------------------------

# Self-contained dummy items (no dataset dependency), one per condition so the
# check also lightly exercises cross-condition tokenization at the seam.
_SANITY_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("sanity_en", "english", "Tell me about the history of tea."),
    ("sanity_zh", "mandarin", "请简单介绍一下大熊猫。"),
    ("sanity_cs", "codeswitched", "Write a short note about 人工智能的发展."),
)


def _sanity(model_cfg: ModelConfig, hf_cache: str | None) -> int:
    from src.extraction.token_positions import resolve_boundary

    loaded = load_model(model_cfg, hf_cache=hf_cache)
    print("=" * 78)
    print(f"model                : {model_cfg.hf_path}  (alias {model_cfg.alias})")
    print(f"device / dtype       : {loaded.device} / {model_cfg.dtype}")
    print(f"n_layers / d_model   : {loaded.n_layers} / {loaded.d_model}")
    print(f"hidden-state stack   : {loaded.n_hidden_states} tensors (0=embeds .. {loaded.n_layers}=last block)")
    # A few layers spread across the stack, just to show shapes.
    layers = sorted({0, loaded.n_hidden_states // 2, loaded.n_layers})
    print(f"layers sampled       : {layers}")
    print("-" * 78)
    for item_id, condition, instr in _SANITY_ITEMS:
        b = resolve_boundary(
            loaded.tokenizer,
            instr,
            system_prompt=model_cfg.system_prompt,
            item_id=item_id,
            condition=condition,
        )
        positions = [b.t_inst, *b.t_post_inst]
        acts = loaded.residual_activations(b.ids, positions, layers)
        print(f"[{condition}] {item_id}: {instr}")
        print(
            f"    seq_len={len(b.ids)}  t_inst={b.t_inst} "
            f"({loaded.tokenizer.decode([b.ids[b.t_inst]])!r})  "
            f"|t_post_inst|={len(b.t_post_inst)}  "
            f"suffix={loaded.tokenizer.decode(b.suffix_ids)!r}"
        )
        print(
            f"    activations shape={tuple(acts.shape)} "
            f"[n_positions={len(positions)}, n_layers={len(layers)}, d_model={loaded.d_model}]"
        )
    print("-" * 78)
    print("sanity OK: model loads, boundaries resolve, activations have the right shape.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", help="YAML configs, merged left to right")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="k.p=v")
    parser.add_argument(
        "--sanity",
        action="store_true",
        help="load the model, resolve boundaries for 2-3 dummy items, print activation shapes",
    )
    args = parser.parse_args(argv)

    from src.config import ConfigError, load_config

    try:
        cfg = load_config(*args.configs, overrides=args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    from src.utils import setup_logging

    setup_logging(cfg.run.log_level)

    if not args.sanity:
        print("nothing to do; pass --sanity to load the model and print activation shapes")
        return 0
    return _sanity(cfg.model, cfg.paths.hf_cache)


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parent.parent.parent
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    raise SystemExit(main())
