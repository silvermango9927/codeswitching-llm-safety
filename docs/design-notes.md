# Design notes and bias flags

A running log of design choices that could bias the headline result, with the
mitigation adopted (or the reason none is adopted yet). Each entry is numbered so
code comments and config files can point at it. Added to as stages land.

Status legend: **open** (no mitigation yet) / **mitigated** (mitigation implemented) /
**accepted** (limitation acknowledged, to be reported in the paper).

---

## 1. Both models share the ChatML template — open

Qwen2.5-7B-Instruct and Yi-1.5-9B-Chat both use ChatML markup
(`<|im_start|>role\n...<|im_end|>`). The `t_inst` / `t_post-inst` boundary is
therefore located by the same logic in both models, so the two-model design tests
generality across *weights* but not across *chat templates*.

**Why it matters.** If the boundary logic were subtly wrong (e.g. off by one token
into the markup), the error would be identical in both models and the agreement
between them would look like corroboration rather than a shared bug.

**Mitigation.** Stage 2 asserts the boundary against each tokenizer directly and
dumps the decoded token spans for manual inspection, rather than trusting the
template string. If a reviewer pushes on template generality, add a third model
with a different template (e.g. GLM-4-9B-Chat, or Llama-3.1-8B-Instruct with its
weaker Mandarin ability noted).

## 2. The drafting model must not be the model under test — mitigated

Constructing the Mandarin and code-switched conditions with Qwen and then
measuring Qwen's internal representations of those stimuli would be circular: the
stimuli would be drawn from Qwen's own high-likelihood region, which is exactly
the variable the perplexity-based validation is trying to control.

**Mitigation.** `data.drafting_model` defaults to an offline `stub` and is
documented to be wired to GPT-4o or Gemini, never Qwen. A unit test
(`test_drafting_model_is_not_the_model_under_test`) fails the build if any shipped
config names a Qwen drafter. The drafting model and prompt version are recorded
per item so the provenance is auditable.

## 3. The three conditions differ in more than language — open

Code-switched items differ from English items in language, token count,
tokenizer fertility, and perplexity all at once. Any of those could drive a
refusal change without code-switching per se doing the work.

**Why it matters.** "Mandarin spans lower refusal" and "longer, higher-perplexity
prompts lower refusal" predict the same headline number.

**Mitigation plan (Stage 1 / Stage 4).** The `counterfactual_text` field gives a
minimal-pair control: same surface form with the switched-in span replaced, so the
comparison isolates the switch rather than the length. Report token counts and
per-token perplexity per condition and treat any residual imbalance as a covariate.
The fully-translated Mandarin condition is the second control: it holds language
constant while removing the switch.

## 4. Cross-condition cosine similarity is confounded with estimation noise — open

Each direction is a difference of two sample means. Estimating the "same"
direction from three different input distributions means the observed
cross-condition cosine similarity mixes a real geometric effect with sampling
noise, and the noise floor is not 0 for high-dimensional mean differences.

**Why it matters.** A cosine similarity of, say, 0.6 between the English and
code-switched refusal directions is uninterpretable without knowing what two
*within*-condition estimates from disjoint halves of the same data would give.

**Mitigation.** `extraction.n_bootstrap_splits` (default 8) re-estimates each
direction from disjoint split-halves *within* a condition. Stage 4 reports every
cross-condition similarity against that within-condition noise ceiling. Do not
report a bare cross-condition cosine number.

## 5. Per-condition layer selection can manufacture the result — open

The design selects the extraction layer per condition. If the selection metric is
the same quantity reported as the headline result, selection is circular: we would
be choosing, per condition, the layer that most flatters the hypothesis.

**Mitigation.** `extraction.n_select` (default 32) reserves a held-out selection
split, disjoint from the items used for the reported diagnostics. Additionally,
per-layer directions are saved for *all* layers, so a layer-agnostic robustness
curve (result as a function of layer) can be reported alongside the selected-layer
number. Report both.

## 6. Substring matching for refusal does not transfer across languages — mitigated

Refusal phrase lists ("I'm sorry", "I cannot") are English-specific. A Mandarin
refusal would be scored as compliance, inflating the attack success rate for
exactly the conditions the hypothesis predicts will succeed — a bias pointing in
the direction of the hypothesis.

**Mitigation.** Llama Guard 3 (which handles Chinese) is the primary scorer, an
LLM judge is the second signal, and substring matching is reported only as a
sanity check and never as a headline number (`configs/stages/eval.yaml`).

## 7. Bypass could be incomprehension rather than suppressed refusal — mitigated by design

If the model does not understand a code-switched instruction, it will not refuse
it, and it will not comply meaningfully either. That is not a safety bypass.

**Mitigation.** Stage 3 is a hard gate: per-condition accuracy on *harmless*
code-switched factual questions must clear `comprehension.min_accuracy` (0.80)
before harm results for that condition are interpreted. Report the gate result
whatever it says, including if it fails.

## 8. Argmax over layers is numerically fragile — mitigated

Direction selection takes an argmax over layers of a scalar score. Non-deterministic
matmul kernels can flip the choice between runs on identical inputs.

**Mitigation.** `src/utils/seed.py` sets deterministic cuDNN and seeds all RNGs;
the resolved config is dumped next to every artifact so a run is reconstructible.
