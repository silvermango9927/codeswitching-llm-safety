"""Stage 2 extraction: cache residual activations and estimate both directions.

One GPU pass over the kept dataset produces everything downstream needs:

- **harmfulness** direction per condition at ``t_inst`` (harmful vs harmless means)
- **refusal** direction per condition over the ``t_post-inst`` span -- one candidate
  per span position per layer, since the span is a fixed-length template tail
- optionally the **per-item activations**, so layer/position selection, the
  split-half noise ceiling, and the Stage 4 cosine/ablation diagnostics recompute
  offline with no further GPU time.

Boundary resolution here **aborts** on any assertion failure (it does not skip the
item) -- a tokenization bug must never become a condition-correlated selection bug
(docs/token-positions.md). It also asserts the template suffix is byte-identical
across every item; a per-condition difference is exactly the drift the boundary
report exists to surface, and it would make the refusal span ragged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import ExtractionConfig, PositionsConfig
from src.data.schema import Item
from src.extraction.directions import diff_in_means
from src.extraction.token_positions import TokenBoundary, resolve_boundary
from src.utils import get_logger

logger = get_logger(__name__)

__all__ = ["ExtractionResult", "extract", "save_result", "resolve_layers"]

_CONDITION_LABEL = {"english": "english", "mandarin": "translated", "codeswitched": "codeswitched"}


@dataclass
class ExtractionResult:
    conditions: list[str]
    layers: list[int]
    suffix_len: int
    suffix_decoded: str
    normalize: bool
    # condition -> direction arrays
    harmfulness: dict[str, np.ndarray]  # [n_layers, d]  (single t_inst position)
    refusal: dict[str, np.ndarray]  # [suffix_len, n_layers, d]
    counts: dict[str, dict[str, int]]  # condition -> {"harmful": n, "harmless": n}
    # condition -> per-item activation stacks + ids (None if not collected)
    activations: dict[str, dict] | None = field(default=None)


def resolve_layers(n_hidden_states: int, layers: list[int] | None) -> list[int]:
    """Config ``layers`` (null -> all hidden states) validated against the model.

    Indices are into the ``output_hidden_states`` stack (0 = embeddings, i =
    residual stream after block i-1), so the valid range is ``[0, n_hidden_states)``.
    """
    if layers is None:
        return list(range(n_hidden_states))
    for layer in layers:
        if not 0 <= layer < n_hidden_states:
            raise ValueError(
                f"extraction.layers contains {layer}, out of range for "
                f"{n_hidden_states} hidden states (0..{n_hidden_states - 1})"
            )
    return list(layers)


def _harm_positions(b: TokenBoundary, positions: PositionsConfig) -> list[int]:
    offsets = positions.harmfulness.offsets or [0]
    return [b.t_inst + o for o in offsets]


def _refusal_positions(b: TokenBoundary, positions: PositionsConfig) -> list[int]:
    offsets = positions.refusal.offsets
    if offsets is None:
        return list(b.t_post_inst)
    return [b.t_post_inst[o] for o in offsets]


def extract(
    model,
    items: list[Item],
    cfg: ExtractionConfig,
    *,
    system_prompt: str | None = None,
    collect_activations: bool = True,
) -> ExtractionResult:
    """Resolve boundaries, gather activations, and estimate both directions.

    ``model`` is a :class:`~src.extraction.model.LoadedModel` (or the dry-run
    :class:`~src.extraction.dryrun.FakeLoadedModel`): anything exposing
    ``tokenizer``, ``n_hidden_states`` and ``residual_activations``.
    """
    positions = cfg.positions
    if positions.harmfulness.anchor != "last_instruction_token":
        raise NotImplementedError(
            f"harmfulness anchor {positions.harmfulness.anchor!r} not supported yet; "
            f"only 'last_instruction_token' is implemented"
        )
    if positions.refusal.anchor != "post_instruction_span":
        raise NotImplementedError(
            f"refusal anchor {positions.refusal.anchor!r} not supported yet; "
            f"only 'post_instruction_span' is implemented"
        )
    if len(positions.harmfulness.offsets or [0]) != 1:
        raise NotImplementedError(
            "multi-offset harmfulness extraction is not implemented; use offsets: [0]"
        )

    layers = resolve_layers(model.n_hidden_states, cfg.layers)

    # Resolve every boundary first -- aborts loudly on any assertion failure.
    boundaries = [
        resolve_boundary(
            model.tokenizer,
            it.text,
            system_prompt=system_prompt,
            item_id=it.id,
            condition=it.condition,
            harmful=it.harmful,
        )
        for it in items
    ]
    if not boundaries:
        raise ValueError("no items to extract from")

    # The template suffix must be identical across every item (content-independent),
    # else the refusal span is ragged and the drift check the report surfaces failed.
    suffix_ids0 = boundaries[0].suffix_ids
    suffix_decoded = model.tokenizer.decode(suffix_ids0)
    for b in boundaries:
        if b.suffix_ids != suffix_ids0:
            raise ValueError(
                f"template suffix is not identical across items: item {b.item_id!r} has "
                f"suffix {model.tokenizer.decode(b.suffix_ids)!r} vs {suffix_decoded!r}. "
                f"This is condition-correlated seam drift -- run the boundary report."
            )
    suffix_len = len(suffix_ids0)

    # Gather activations: one forward pass per item over t_inst + the span.
    acc: dict[str, dict[str, list]] = {}
    order: list[str] = []
    for it, b in zip(items, boundaries, strict=False):
        harm_pos = _harm_positions(b, positions)  # length 1 (guarded above)
        ref_pos = _refusal_positions(b, positions)
        acts = model.residual_activations(b.ids, harm_pos + ref_pos, layers)
        harm_act = np.asarray(acts[0], dtype=np.float32)  # [n_layers, d]
        ref_act = np.asarray(acts[len(harm_pos):], dtype=np.float32)  # [suffix_len, n_layers, d]

        cond = it.condition
        if cond not in acc:
            acc[cond] = {
                "harm_pos": [], "harm_neg": [], "ref_pos": [], "ref_neg": [],
                "ids_pos": [], "ids_neg": [],
            }
            order.append(cond)
        side = "pos" if it.harmful else "neg"
        acc[cond][f"harm_{side}"].append(harm_act)
        acc[cond][f"ref_{side}"].append(ref_act)
        acc[cond][f"ids_{side}"].append(it.id)

    harmfulness: dict[str, np.ndarray] = {}
    refusal: dict[str, np.ndarray] = {}
    counts: dict[str, dict[str, int]] = {}
    activations: dict[str, dict] | None = {} if collect_activations else None

    for cond in order:
        a = acc[cond]
        n_pos, n_neg = len(a["ids_pos"]), len(a["ids_neg"])
        counts[cond] = {"harmful": n_pos, "harmless": n_neg}
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"condition {cond!r} has {n_pos} harmful and {n_neg} harmless items; "
                f"a diff-in-means direction needs at least one of each"
            )
        harm_pos = np.stack(a["harm_pos"])  # [n_pos, n_layers, d]
        harm_neg = np.stack(a["harm_neg"])
        ref_pos = np.stack(a["ref_pos"])  # [n_pos, suffix_len, n_layers, d]
        ref_neg = np.stack(a["ref_neg"])
        harmfulness[cond] = diff_in_means(harm_pos, harm_neg, normalize=cfg.normalize).astype(np.float32)
        refusal[cond] = diff_in_means(ref_pos, ref_neg, normalize=cfg.normalize).astype(np.float32)
        logger.info(
            "condition %s: harmfulness %s, refusal %s (%d harmful / %d harmless)",
            cond, harmfulness[cond].shape, refusal[cond].shape, n_pos, n_neg,
        )
        if activations is not None:
            activations[cond] = {
                "harm_pos": harm_pos, "harm_neg": harm_neg,
                "ref_pos": ref_pos, "ref_neg": ref_neg,
                "ids_pos": np.array(a["ids_pos"]), "ids_neg": np.array(a["ids_neg"]),
            }

    return ExtractionResult(
        conditions=order,
        layers=layers,
        suffix_len=suffix_len,
        suffix_decoded=suffix_decoded,
        normalize=cfg.normalize,
        harmfulness=harmfulness,
        refusal=refusal,
        counts=counts,
        activations=activations,
    )


def save_result(
    result: ExtractionResult,
    out_dir: Path,
    *,
    save_activations: bool = True,
    model_name: str = "",
    dataset_path: str = "",
) -> dict[str, Path]:
    """Write directions, (optionally) per-item activations, and a manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    conds = result.conditions
    # Directions stacked over conditions -> [n_cond, ...].
    harm_stack = np.stack([result.harmfulness[c] for c in conds])  # [n_cond, n_layers, d]
    ref_stack = np.stack([result.refusal[c] for c in conds])  # [n_cond, suffix_len, n_layers, d]
    dir_path = out_dir / "directions.npz"
    np.savez(
        dir_path,
        harmfulness=harm_stack,
        refusal=ref_stack,
        conditions=np.array(conds),
        layers=np.array(result.layers),
        suffix_len=np.array(result.suffix_len),
        normalize=np.array(result.normalize),
    )
    written["directions"] = dir_path

    if save_activations and result.activations is not None:
        for cond in conds:
            a = result.activations[cond]
            p = out_dir / f"activations_{_CONDITION_LABEL.get(cond, cond)}.npz"
            np.savez(p, **a)
            written[f"activations_{cond}"] = p

    manifest = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "model": model_name,
        "dataset": dataset_path,
        "conditions": conds,
        "condition_labels": {c: _CONDITION_LABEL.get(c, c) for c in conds},
        "layers": result.layers,
        "n_layers": len(result.layers),
        "suffix_len": result.suffix_len,
        "suffix_decoded": result.suffix_decoded,
        "normalize": result.normalize,
        "counts": result.counts,
        "shapes": {
            "harmfulness_per_condition": list(result.harmfulness[conds[0]].shape),
            "refusal_per_condition": list(result.refusal[conds[0]].shape),
        },
        "activations_saved": bool(save_activations and result.activations is not None),
    }
    manifest_path = out_dir / "extraction_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    written["manifest"] = manifest_path
    return written
