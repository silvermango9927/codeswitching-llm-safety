"""Stage 2: two-direction extraction.

Modules:
  ``model``            model loading (bf16/CUDA, config-driven) and residual-stream
                       activation caching at chosen (layer, token_position) pairs
  ``token_positions``  resolve t_inst / t_post-inst per item from the tokenizer, with
                       hard assertions A1-A6 that abort on any seam error
                       (docs/token-positions.md; named ``token_positions`` rather
                       than the doc's ``positions`` -- design-notes #37)
  ``directions``       diff-in-means direction estimation (pure numpy)
  ``extract``          the one-pass extraction: gather activations + estimate both
                       directions per condition, save directions/activations/manifest
  ``dryrun``           offline fake tokenizer + fake model, so the whole stage runs
                       and is tested with no torch/GPU/network (design-notes #38)
  ``select``           per-condition layer/position selection on a held-out split
                       (offline proxy for behavioural selection; design-notes #39)
"""
