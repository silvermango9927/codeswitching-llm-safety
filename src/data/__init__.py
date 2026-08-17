"""Stage 1: dataset construction.

Planned modules (added in Stage 1, not yet present):
  ``ascend``        load CAiRE/ASCEND, mine intra-sentential switch points,
                    summarise attested switch-point structures
  ``construct``     build the english / mandarin / codeswitched conditions from a
                    user-supplied base instruction set
  ``drafting``      pluggable external drafting model (stub | openai | google)
  ``validation``    back-translation, per-token perplexity, counterfactual
                    removal, multi-judge naturalness
  ``schema``        the per-item record and its (de)serialisation
"""
