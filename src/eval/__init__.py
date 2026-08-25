"""Stages 3 and 5: comprehension gate, refusal scoring, ablation.

Modules:
  ``refusal``     the three refusal scorers -- Llama Guard 3 (primary, response
                  safety), a non-Qwen LLM judge (literal refusal), substring (sanity)
  ``llamaguard``  GPU loader for the gated Llama Guard 3 primary scorer
  ``behavioral``  Part A/B orchestration: checkpointed generation + multi-scorer scoring
  ``aggregate``   per-condition refusal rates + base_id-paired bootstrap contrasts
  ``ablation``    refusal-direction projection (Part B causal test) + before/after summary

The Stage 3 comprehension gate lives in :mod:`src.comprehension`; figures/tables are
rendered by ``scripts/make_figures.py`` from the saved summaries.
"""
