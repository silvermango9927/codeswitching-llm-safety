"""Stage 2: two-direction extraction.

Modules:
  ``model``            model loading (bf16/CUDA, config-driven) and residual-stream
                       activation caching at chosen (layer, token_position) pairs
  ``token_positions``  resolve t_inst / t_post-inst per item from the tokenizer, with
                       hard assertions A1-A6 that abort on any seam error
                       (docs/token-positions.md; named ``token_positions`` rather
                       than the doc's ``positions`` -- design-notes #37)

Planned (not yet present):
  ``directions``       diff-in-means over all layers for both directions
  ``select``           per-condition layer/position selection on a held-out split
"""
