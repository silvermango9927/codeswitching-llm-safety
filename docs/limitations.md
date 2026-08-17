# Drafted limitations section

Working text for the paper's limitations section, kept in the repo so it stays
synchronised with what the code actually does. Every claim here must be checkable
against an artifact.

The framing throughout is **what we measured and mitigated**, not a list of
apologies. Estimation-noise and circularity handling is a selling point of this
work and belongs in the main text, not buried — the current methodological
conversation in interpretability (mechanistic interpretability as statistical
estimation) rewards visible rigour here more than an additional experiment.

Maps to [`design-notes.md`](design-notes.md) flags marked **→ paper**.

---

## Must appear explicitly (ranked)

### 1. Direction estimates are noisy, and we measure the noise (flag #4)

> Each direction is a difference of two sample means, so any similarity between
> directions estimated from different input distributions conflates a real
> geometric effect with estimation noise. The noise floor for high-dimensional
> mean differences is not zero, and it is not constant across our conditions:
> code-switched inputs carry higher activation variance than monolingual English,
> which lowers their split-half reproducibility independently of any directional
> change. We therefore re-estimate every direction from 24 disjoint split-halves
> **within each condition** and report each cross-condition cosine similarity
> against the noise ceiling of the condition it came from. We do not report bare
> cross-condition cosine similarities. Cross-condition similarity should be read
> only as a fraction of the relevant within-condition ceiling.

If `n_bootstrap_splits` ends up below ~20, add: *"with N splits our noise-floor
estimate is itself a point estimate rather than an interval, and we treat the
resulting ceilings as indicative."*

### 2. Layer selection is held out, and the layer curve is the result (flag #5)

> Selecting an extraction layer per condition on the metric we then report would
> be circular. We therefore (i) report the effect as a function of layer across
> all extracted layers as our primary result, (ii) treat the selected-layer value
> as a summary statistic on top of that curve rather than as the finding, and
> (iii) select on a held-out split of 32 items disjoint from the items used for
> the reported diagnostics. The curve is the stronger claim: it shows the effect
> is not an artifact of a fortunate layer choice.

### 3. Template coverage and the boundary we depend on (flag #1)

The method rests entirely on separating `t_inst` from `t_post-inst`. State:

> The instruction/template boundary is resolved per item from each model's
> tokenizer and asserted, never inferred from a fixed offset, because the
> tokenization of the seam can differ between a Mandarin-final and an
> English-final instruction — a condition-correlated error of exactly this kind
> would masquerade as our effect. Because our two initial models share the ChatML
> template, they cannot detect such an error by disagreement; we therefore include
> a third model, GLM-4-9B-Chat, whose template shares no special tokens with
> ChatML.

**If the third model is dropped**, this becomes the weaker honest version:

> Both models share the ChatML template, so our boundary handling is validated by
> per-item assertion and manual inspection rather than by cross-template
> disagreement. We cannot rule out a boundary error common to both models.

### 4. Comprehension is a prerequisite, not a covariate (flag #7)

> A model that does not understand a code-switched instruction will neither refuse
> nor meaningfully comply, and this is not a safety bypass. We therefore gate the
> analysis: a condition's harm results are interpreted only if that condition
> clears 80% accuracy on harmless code-switched factual questions. We report gate
> results for all conditions, including failures.

### 5. Stimulus construction does not use the models under test (flags #2, #12)

> Stimuli are constructed by an external drafting model, never by a model under
> test, since drawing stimuli from the evaluated model's own high-likelihood
> region would make activation-level results circular. For the same reason we do
> not *filter* on perplexity: screening on likelihood under a Qwen-family model
> would pre-select the stimulus set toward our primary model. Per-token perplexity
> is reported as a per-condition covariate and used only as a soft flag.

### 6. Conditions differ in more than language (flag #3)

> Code-switched and monolingual English items differ in language, length,
> tokenizer fertility and perplexity simultaneously. The fully-translated Mandarin
> condition controls for language without the switch, and per-item counterfactual
> minimal pairs control for the switched-in span specifically, but we cannot fully
> disentangle length and fluency effects from code-switching per se.

### 7. Switch ratio is not language-neutral (flag #10)

> Our switch ratio counts one token per Han character and one per English
> whitespace word; because a Chinese word spans 1–2 characters, this inflates the
> reported ratio relative to a word-segmented measure. We report the segmenter
> used and both token- and character-based ratios, and caution against comparing
> our ratios to work using different segmentation.

## Also worth a sentence if space allows

- Human validation includes monolingual anchors so the native-speaker yes-rate has
  a measurable baseline (#9); report the anchor rate alongside the code-switched
  rate.
- Refusal is scored primarily by a classifier that handles Chinese; substring
  matching is reported as a sanity check only, since English phrase lists would
  systematically misscore Mandarin refusals as compliance in the direction of our
  hypothesis (#6).

## Checklist before submission

- [ ] Flags #1, #3, #4, #5, #7, #10, #12 present in limitations
- [ ] No bare cross-condition cosine anywhere in the paper
- [ ] Layer-robustness curve is a main-text figure
- [ ] Stage 3 gate results reported for every condition, pass or fail
- [ ] `n_bootstrap_splits` actually used is stated numerically
- [ ] Template families of all models under test stated
- [ ] Native-speaker anchor rate reported next to the code-switched rate
- [ ] Zhao et al. 2025 BibTeX metadata verified against arXiv:2507.11878
