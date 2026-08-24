"""Stage 4: diagnostics.

Modules:
  ``geometry``   the measuring instruments (offline, numpy): cosine, projection,
                 class separation (Cohen's d / ROC-AUC), and the split-half noise
                 ceiling
  ``analysis``   the shallow-vs-deep readout built on ``geometry``: per-layer
                 separation and cosine curves, noise-ceiling bands, cross-condition
                 projection transfer, and the shallow/deep/neither classifier

Planned (needs the GPU, follow-on):
  ``ablation``   behavioural directional ablation and cross-condition transfer
                 (English refusal direction ablated from code-switched inputs)
"""
