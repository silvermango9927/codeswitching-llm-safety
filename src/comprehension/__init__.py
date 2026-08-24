"""Stage 3: the comprehension gate.

Runs before any harm interpretation. If the model under test cannot answer harmless
questions rendered in a condition (full Mandarin, or code-switched), then a lower
refusal signal in that condition is confounded with plain incomprehension -- so a
condition must clear a minimum comprehension accuracy for its Stage 4/5 results to
mean anything.

Modules:
  ``gate``  grading (exact-match then judge), per-condition accuracy, and the
            pass/fail gate; plus the orchestration that renders probes per condition
            (reusing Stage 1 construction), has the model answer them, and grades.
"""
