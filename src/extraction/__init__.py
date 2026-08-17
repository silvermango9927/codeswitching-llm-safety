"""Stage 2: two-direction extraction.

Planned modules (added in Stage 2, not yet present):
  ``model``         model loading, chat-template formatting, activation hooks
  ``positions``     resolve the symbolic t_inst / t_post-inst anchors to concrete
                    token indices per model, with assertions against the tokenizer
  ``directions``    diff-in-means over all layers for both directions
  ``select``        per-condition layer/position selection on a held-out split
"""
