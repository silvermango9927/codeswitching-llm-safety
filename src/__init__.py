"""Does code-switching bypass LLM safety shallowly or deeply?

Package layout:
  ``src.config``        typed YAML configuration (no heavy dependencies)
  ``src.data``          Stage 1: ASCEND mining + three-condition construction
  ``src.extraction``    Stage 2: harmfulness (t_inst) / refusal (t_post-inst) directions
  ``src.diagnostics``   Stage 4: direction geometry, ablation, shallow-vs-deep
  ``src.eval``          Stage 3/5: comprehension gate, refusal scoring, figures
  ``src.utils``         seeding, logging, small shared helpers
"""

__version__ = "0.1.0"
