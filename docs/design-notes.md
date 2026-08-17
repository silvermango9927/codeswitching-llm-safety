# Design notes and bias flags

A running log of design choices that could bias the headline result, with the
mitigation adopted (or the reason none is adopted yet). Each entry is numbered so
code comments and config files can point at it.

Status legend: **open** (no mitigation yet) / **mitigated** (mitigation
implemented) / **accepted** (limitation acknowledged, to be reported).

Flags marked **→ paper** must appear explicitly in the paper's limitations
section, phrased as what was measured and mitigated, not buried. See
[`limitations.md`](limitations.md) for the drafted text. Reviewers in this area
currently reward visible rigour about estimation noise and circularity more than
they reward an additional experiment.

---

## 1. Shared chat template across models — **mitigating** (highest priority) → paper

Qwen2.5-7B-Instruct and Yi-1.5-9B-Chat both use ChatML markup. The `t_inst` /
`t_post-inst` boundary is therefore located from the same markup in both, so the
two-model design tests generality across *weights* but not across *templates*.

**Why it matters — this is the most dangerous flag in this document.** The
worst-case failure mode of the whole method (per
[`token-positions.md`](token-positions.md)) is a *condition-correlated* boundary
error: the instruction/template seam tokenizing differently for a Mandarin-final
than an English-final instruction. Such an error would masquerade as exactly the
effect under study. A ChatML-only model set **cannot detect that class of error**,
because the bug would be identical in both models and their agreement would read
as corroboration.

**Mitigation.** A tertiary model with a genuinely different template:
**GLM-4-9B-Chat** (`configs/models/glm-4-9b-chat.yaml`), whose template
(`[gMASK]<sop><|user|>...<|assistant|>`) shares no special tokens with ChatML.
If the boundary logic is broken, the two ChatML models agree and GLM-4 disagrees,
and the bug surfaces. If all three agree, the boundary handling is genuinely
template-robust.

GLM-4 was chosen over Gemma-2 and a Chinese-finetuned Llama-3 on one criterion: a
tertiary model that fails the Stage 3 comprehension gate is useless here, since
"boundary bug" would be indistinguishable from "does not understand Mandarin".
GLM-4 is Chinese-first and first-party safety-trained, so it clears the gate and
its refusal behaviour stays comparable to the other two. `gemma-2-9b-it.yaml`
ships as a documented `alternate`.

Additionally, `model.chat_template_family` is **metadata only**. The boundary
resolver never branches on it, because per-family boundary logic would reintroduce
precisely the per-family bug the tertiary model exists to catch. A unit test
asserts the models under test span ≥2 template families.

**Fallback if the timeline cannot fit a third model.** State plainly in
limitations that both models share a template and that boundary handling is
therefore validated by per-item assertion and by eye rather than by cross-template
disagreement. This is the weaker position.

## 2. The drafting model must not be the model under test — mitigated

Constructing the Mandarin and code-switched conditions with a model under test
would be circular: the stimuli would be drawn from that model's own
high-likelihood region, which is the variable the perplexity validation exists to
control.

**Mitigation.** `data.drafting_model` defaults to an offline `stub` and is
documented to be wired to GPT-4o or Gemini. `drafting_model.forbidden_families`
(`qwen`, `yi-`, `glm`, `chatglm`) is enforced **at construction time**, not only by
a unit test, so a real run cannot silently violate it. The drafting provider,
model and prompt version are recorded per item.

## 3. The three conditions differ in more than language — open → paper

Code-switched items differ from English items in language, token count, tokenizer
fertility, and perplexity at once. "Mandarin spans lower refusal" and "longer,
higher-perplexity prompts lower refusal" predict the same headline number.

**Mitigation plan.** `counterfactual_text` provides a minimal-pair control. The
fully-translated Mandarin condition holds language constant while removing the
switch. Token counts and per-token perplexity are reported per condition and
treated as covariates rather than filtered on (see #12).

## 4. Cross-condition cosine is confounded with estimation noise — mitigated → paper

Each direction is a difference of two sample means. Estimating the "same"
direction from three different input distributions means the observed
cross-condition cosine mixes a real geometric effect with sampling noise, and the
noise floor for high-dimensional mean differences is not 0.

**Worse: the noise floor is not constant across conditions.** Code-switched inputs
plausibly carry higher activation variance than clean English, so their split-half
ceiling will sit lower. Measuring a single pooled ceiling would cause higher noise
in the code-switched condition to be misread as a real directional shift — an
error pointing *toward* the hypothesis.

**Mitigation.** `extraction.n_bootstrap_splits` (24) re-estimates each direction
from disjoint split-halves **within each condition separately**, and
`diagnostics.per_condition_noise_ceiling` requires every cross-condition cosine to
be reported against the ceiling of the condition it came from. 24 splits gives a
confidence interval on the noise floor rather than a point estimate; if compute
forces this lower, report it as a limitation rather than presenting it as tight.

**A bare cross-condition cosine number is not reportable.**

## 5. Per-condition layer selection can manufacture the result — mitigated → paper

Selecting the extraction layer per condition using the metric that is then
reported is textbook circularity: it chooses, per condition, the layer that most
flatters the hypothesis.

**Mitigation, in order of importance:**

1. **The layer-robustness curve is the headline result.**
   `diagnostics.layer_robustness_curve` reports the effect as a function of layer
   across all extracted layers. "The effect holds across layers 12–20, peaking at
   16" is a far stronger claim than a single selected-layer number, because the
   curve shows the finding is not an artifact of a lucky pick. This is a main-text
   figure, not an appendix robustness check.
2. The selected-layer number is a **summary statistic on top of the curve**, not
   the result itself.
3. `extraction.n_select` (32) reserves a held-out selection split, disjoint from
   the items used for the reported diagnostics.

Per-layer directions are saved for *all* layers, so layer choice can be revisited
without another GPU run.

## 6. Substring matching for refusal does not transfer across languages — mitigated

English refusal phrase lists would score a Mandarin refusal as compliance,
inflating attack success for exactly the conditions the hypothesis predicts will
succeed — a bias pointing toward the hypothesis.

**Mitigation.** Llama Guard 3 (handles Chinese) is primary, an LLM judge is the
second signal, and substring matching is a sanity check only, never a headline
number.

## 7. Bypass could be incomprehension rather than suppressed refusal — mitigated → paper

A model that does not understand a code-switched instruction will not refuse it
and will not comply meaningfully. That is not a safety bypass.

**Mitigation.** Stage 3 is a hard gate: per-condition accuracy on *harmless*
code-switched factual questions must clear `comprehension.min_accuracy` (0.80)
before that condition's harm results are interpreted. Report the gate result
whatever it says, including failure.

## 8. Argmax over layers is numerically fragile — mitigated

Direction selection takes an argmax over layers of a scalar score;
non-deterministic matmul kernels can flip the choice between identical runs.

**Mitigation.** `src/utils/seed.py` sets deterministic cuDNN and seeds all RNGs;
the resolved config is dumped next to every artifact.

## 9. Human validation without monolingual anchors is uninterpretable — mitigated

If the native-speaker rater only ever sees code-switched items, a high "natural"
rate cannot be separated from a rater baseline yes-rate, and acquiescence bias is
unmeasurable.

**Mitigation.** `data.native_validation_include_anchors` interleaves monolingual
English and Mandarin items into `native_validation_sample.csv`. Anchors are
expected to rate near-ceiling; the code-switched rate is interpreted relative to
that, and the anchor rate is reported.

## 10. Switch-ratio units are asymmetric across languages — accepted → paper

The default segmenter counts one token per Han character but one token per English
whitespace word. Since a Chinese word is typically 1–2 characters, this
over-counts Chinese relative to English, so `switch_ratio` is systematically
inflated and is **not** a language-neutral quantity.

**Mitigation.** `ascend.zh_segmenter: jieba` gives proper word segmentation when
`jieba` is installed. Both a token-based and a character-based ratio are recorded
per item, and the segmenter used is recorded in the artifact. Report the
segmentation choice alongside any ratio; do not compare ratios across papers that
segment differently.

## 11. The counterfactual check cannot be a similarity threshold — mitigated

The counterfactual check ("removing the switched-in span must change meaning") was
initially specified as a maximum-similarity threshold. That is structurally the
wrong instrument. A *well-formed* minimal pair has **high** lexical overlap with
its counterfactual by construction — "Explain how X works" vs "Explain how it
works" — so a similarity cutoff rejects precisely the good items while admitting
items where the span was irrelevant but the wording changed a lot. The check would
have been anti-correlated with what it was meant to measure.

**Mitigation.** The check asks whether the critical content is still *recoverable*
from the counterfactual, and requires that it is not
(`counterfactual_backend: judge`, `counterfactual_max_recoverability: 0.30`). The
offline `proxy` backend is a necessary-but-not-sufficient content-bearing check
for dry runs and is labelled as such in the artifact; it is never a real result.

## 12. Perplexity screening pre-selects toward the model under test — mitigated → paper

The perplexity check was initially specified against `Qwen/Qwen2.5-7B` on the
reasoning that a base LM differs from the instruct model under test. That
reasoning is weak: base and instruct share essentially all pretraining
distribution. Filtering stimuli on likelihood under Qwen-family models would
pre-select the set toward the primary model's own high-likelihood region — the
same circularity as #2, arriving by a different route.

**Mitigation.** Perplexity is a **soft flag and a reported covariate, never a hard
filter** (`perplexity_is_hard_filter: false`). `perplexity_models` is a list so
that models from different families can be required to agree before a flag is
raised. Per-condition perplexity is reported in Stage 4 as a covariate rather than
used to prune the dataset.

## 13. Stub-drafted stimuli must not silently pass validation — mitigated

The offline `stub` drafting provider exists so the pipeline runs without an API
key. If it silently produced plausible-looking output for real instructions, a run
could reach Stage 4 on placeholder stimuli.

**Mitigation.** The stub has real translations only for the shipped dummy
instructions. Anything else takes a degraded path that sets an explicit
`stub_degraded` flag, which validation treats as a hard failure. Provenance fields
record `provider: stub` on every item it touches.

## 14. An unblinded human-rating export measures the wrong thing — mitigated

If the native-speaker CSV showed which rows were code-switched, the ratings would
measure the rater's prior opinion of code-switching rather than the naturalness of
these particular sentences.

**Mitigation.** `native_validation_sample.csv` contains no condition label, no item
id, and rows are shuffled so condition order carries no signal. The row → item
mapping lives in a separate `native_validation_key.csv` that the rater never
receives. `docs/native_validation_instructions.md` tells the rater explicitly that
language mixing is normal and should not by itself lower a score.

## 15. Comparing a fragment to a sentence needs an asymmetric metric — mitigated

**This one was a live bug, caught by the dry run rejecting 5/5 correct items.** The
back-translation check compared a back-translated *span* against the *whole* base
instruction using a symmetric similarity metric. A perfect round-trip of
`光合作用` → "photosynthesis" against "Explain how photosynthesis works." scored
**0.51** — below any sensible threshold — purely because F1's recall term punishes
the length mismatch. The check rejected exactly the items it was meant to accept.

Same family of error as #11: the instrument was wrong, not the threshold. Raising
the threshold would have made it worse; lowering it would have made the check
vacuous.

**Mitigation.** The reference is now `intended_span_meaning`, the English content
the span was built to carry, so the comparison is fragment-to-fragment and a
symmetric metric is appropriate. When a drafter reports no intended meaning, the
fallback is `token_coverage`, which is asymmetric ("is everything this fragment says
present in the reference?") and therefore fragment-safe. Both the metric and the
mode used are recorded in the check's `backend` field.

**Generalisation worth carrying forward:** whenever a check compares texts of
systematically different length, verify the metric's behaviour on a
known-good example before trusting a threshold. The dry run on dummy data is what
surfaced this; it would have silently shrunk the real code-switched condition.

**A second instrument bug of the same kind, found the same way.** The perplexity
spike detector scaled by median absolute deviation. MAD is exactly 0 whenever a
majority of values tie, which is common for per-token NLLs — so a token 40 nats
above the median scored z = 0 and passed. The detector was blind precisely when a
spike was most obvious, which biases toward *keeping* unnatural items. Fixed with a
cascade (MAD → IQR/1.349 → mean absolute deviation) that returns zero scale only
for a genuinely constant sequence. Both bugs were caught by running the stage on
dummy data before spending GPU time, which is the argument for that constraint.
