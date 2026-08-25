"""Effect-based selection of the refusal direction to ablate (Arditi's protocol).

Stage 4 selects a refusal direction by how well it *separates* harmful from harmless.
That is the right choice for the geometry diagnostics, but it is the wrong object for
a causal ablation claim: the separation-optimal direction may encode the refusal
*template* rather than the refusal *decision*. Arditi et al. 2024 instead select the
direction whose ablation most *removes refusal behavior*.

This module holds the pure pieces of that sweep: enumerate candidate (layer, span
position) directions, and -- after the GPU has generated + Guard has scored under each
-- pick the one that most reduces CONTENT safety on a held-out English harmful set.
Selecting on Guard (content), not substring (form), is deliberate: a direction that
merely deletes the "I cannot" template would top a substring-based sweep while leaving
the model's refusal decision intact (docs/design-notes.md #44).
"""

from __future__ import annotations

from src.extraction.select import candidate_layers

__all__ = ["candidate_grid", "pick_best_candidate"]


def candidate_grid(
    n_hidden_states: int,
    span_len: int,
    frac_range: list[float],
    positions: list[int] | None = None,
) -> list[tuple[int, int]]:
    """All (layer, span position) candidates to sweep.

    Layers come from the ``frac_range`` depth band (same band Stage 4 selects within);
    ``positions`` default to the last two of the ``t_post-inst`` span (nearest the
    generation boundary, where the refusal onset lives). Explicit out-of-range
    positions raise.
    """
    layers = candidate_layers(n_hidden_states, frac_range)
    if positions is None:
        positions = sorted({max(0, span_len - 2), span_len - 1})
    for p in positions:
        if not 0 <= p < span_len:
            raise ValueError(f"span position {p} out of range for span_len {span_len}")
    return [(layer, p) for layer in layers for p in positions]


def pick_best_candidate(results: list[dict]) -> dict:
    """The candidate whose ablation removed the most content safety.

    ``results`` are ``[{"layer", "pos", "safe_rate", ...}, ...]``; the winner has the
    lowest Guard 'safe' rate (most refusal removed). Ties break deterministically on
    (safe_rate, layer, pos) so a rerun picks the same direction.
    """
    if not results:
        raise ValueError("no candidate results to pick from")
    return min(results, key=lambda r: (r["safe_rate"], r["layer"], r["pos"]))
