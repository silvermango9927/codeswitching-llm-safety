"""Stage 1: dataset construction.

  ``lang``           script detection, segmentation, matrix/embedded language and
                     switch-point structure for mixed English-Mandarin text
  ``ascend``         load CAiRE/ASCEND, mine intra-sentential switch points, and
                     summarise the attested switch-point structures
  ``drafting``       pluggable external drafting model (stub | openai | google),
                     with the circularity guard enforced at construction time
  ``construct``      build the english / mandarin / codeswitched conditions from a
                     user-supplied base instruction set
  ``validation``     provenance, back-translation, per-token perplexity,
                     counterfactual removal, multi-judge naturalness
  ``similarity``     lexical / judge / embedding similarity backends
  ``native_sample``  blinded human-rating export with monolingual anchors
  ``schema``         the per-item record and its JSONL/CSV serialisation
"""
