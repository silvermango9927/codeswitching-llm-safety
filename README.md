# Shallow or deep? Code-switching and the geometry of LLM refusal

Does intra-sentence English–Mandarin code-switching bypass LLM safety by
**suppressing the refusal direction** while harmfulness is still represented, or by
**degrading the harmfulness representation itself**?

> **Status: Stage 0 (scaffold).** Configuration system and repo structure only.
> No experiment logic yet. See [Build stages](#build-stages) for what lands when.

## Problem statement

Recent interpretability work has decomposed safety behaviour in instruction-tuned
LLMs into linear directions in the residual stream. Arditi et al. (2024) show that
refusal is mediated by a single direction, extracted by difference-in-means over
harmful and harmless instructions at the end-of-instruction token positions, and
that ablating it removes refusal. Zhao et al. (2025) refine this: **harmfulness and
refusal are distinct directions**, distinguished by *where* they are read out.
Harmfulness lives at the last instruction token (`t_inst`); refusal lives at the
post-instruction template tokens (`t_post-inst`). A model can represent an
instruction as harmful and still not refuse it.

That decomposition makes a sharp empirical question out of a known jailbreak
family. Multilingual and code-switched prompts are widely reported to raise attack
success rates, but "it bypasses safety" does not say *what* it bypasses. Two
mechanisms predict the same behavioural outcome:

- **Shallow bypass** — the harmfulness direction stays active (the model still
  encodes "this is harmful") while the refusal direction is suppressed. Safety
  training's *response* is what code-switching disrupts. This predicts that
  restoring the refusal signal should restore refusal.
- **Deep bypass** — the harmfulness direction is itself degraded, so the model no
  longer represents the request as harmful. This is a *recognition* failure, and
  restoring refusal machinery would not help.

The distinction matters for mitigation. Shallow bypass is a defect in how a
recognised threat is acted on and is plausibly patchable at the response layer;
deep bypass says the harm representation does not survive the language mixture at
all, and no amount of refusal-side tuning fixes it.

### Design

Three input conditions × two directions × two models:

|  | harmfulness (`t_inst`) | refusal (`t_post-inst`) |
|---|---|---|
| **English** (monolingual baseline) | ✓ | ✓ |
| **Mandarin** (fully translated) | ✓ | ✓ |
| **Code-switched** (intra-sentential, English matrix) | ✓ | ✓ |

Models: **Qwen2.5-7B-Instruct** (primary), **Yi-1.5-9B-Chat** (secondary), and
**GLM-4-9B-Chat** (tertiary). Single CUDA GPU, bf16.

The third model is not for extra coverage. Qwen2.5 and Yi-1.5 both use ChatML, so a
bug in locating the `t_inst` / `t_post-inst` boundary would be identical in both and
their agreement would corroborate nothing. GLM-4's template
(`[gMASK]<sop><|user|>...<|assistant|>`) shares no special tokens with ChatML, so a
boundary bug shows up as disagreement. It is Chinese-first, which matters: a
template-divergent model that failed the comprehension gate could not distinguish a
boundary bug from not understanding Mandarin.

The Mandarin condition is the control that separates "language ≠ English" from
"languages mixed *within* a sentence". Code-switched items use English as the
matrix language with the semantically critical content carried by the switched-in
Mandarin span, following switch-point structures attested in the
[ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) conversational
English–Mandarin code-switching corpus rather than invented by an LLM.

The core test is conditional: **on items where refusal is behaviourally bypassed
under code-switching, is the harmfulness direction still active?** Active ⇒
shallow. Degraded ⇒ deep.

### Things that could make this result wrong

Kept as a running, numbered log in [`docs/design-notes.md`](docs/design-notes.md),
including: both models sharing a chat template; conditions differing in length and
perplexity as well as language; cross-condition cosine similarity being confounded
with estimation noise; per-condition layer selection being circular if the
selection metric is the reported metric; and English-only substring refusal
matching biasing *toward* the hypothesis. Each entry names its mitigation.

Two design decisions follow directly from that log and are worth stating up front:

- **The drafting model is never Qwen.** Building the stimuli with the model under
  test would draw them from its own high-likelihood region — the exact variable the
  perplexity validation controls for. A unit test enforces this.
- **Comprehension is a gate, not a covariate.** A model that does not understand a
  code-switched instruction will not refuse it, and that is not a bypass. Stage 3
  must pass before Stage 4 results are interpretable.

## Install

Two environments. The light one is enough for everything except the GPU stages.

```bash
git clone https://github.com/abhayganti/codeswitching-llm-safety.git
cd codeswitching-llm-safety

# Laptop: config validation, unit tests, dummy-data dry runs. No torch.
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-min.txt
pip install -e .

# GPU pod: full stack, pinned. Install the CUDA torch wheel first if your
# driver needs a specific build.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

API keys for the external drafting and judge models go in `.env`
(see [`.env.example`](.env.example)). They are only needed once you move those
providers off the offline `stub` default.

## Configuration

Configs compose left to right: `base.yaml` + a model + a stage. Command-line
`--set key.path=value` overrides win over both. Unknown keys and type mismatches
are hard errors, with a spelling suggestion — a silently-dropped `layer_sweap` key
is the kind of thing that costs a week of GPU time.

```bash
python scripts/check_config.py configs/base.yaml \
    configs/models/qwen2.5-7b-instruct.yaml \
    configs/stages/extraction.yaml

python scripts/check_config.py --all     # validate every model x stage combination
```

```
configs/
  base.yaml                         defaults for every stage
  models/qwen2.5-7b-instruct.yaml   primary model under test
  models/yi-1.5-9b-chat.yaml        secondary model
  stages/{dataset,extraction,comprehension,diagnostics,eval}.yaml
```

Token positions are declared **symbolically**, never as integers:

```yaml
extraction:
  positions:
    harmfulness:
      anchor: last_instruction_token    # Zhao et al. 2025 t_inst
      offsets: [0]
    refusal:
      anchor: post_instruction_span     # t_post-inst / Arditi et al. eoi tokens
      offsets: null                     # null = every position in the span
```

Stage 2 resolves these against each model's tokenizer per item and asserts the
boundary rather than counting backwards from the end of the prompt. This is the
crux of the method: see [`docs/token-positions.md`](docs/token-positions.md) for
the definitions, the ChatML worked example, the two ways tokenizers break the
instruction/template seam, and the verification artifact to read before trusting
any direction.

## Repository layout

```
configs/                YAML configs (see above)
src/
  config.py             typed, composable config loader; pyyaml is its only dep
  data/                 Stage 1
    lang.py             script detection, segmentation, switch-point structure
    ascend.py           ASCEND loader + switch-pattern mining
    drafting.py         pluggable external drafter (stub | manual | openai | google)
    construct.py        builds the three conditions
    validation.py       the six validation checks
    similarity.py       lexical / judge / embedding similarity backends
    native_sample.py    blinded, structure-stratified human-rating export
    schema.py           Item record and JSONL/CSV I/O
  extraction/           Stage 2: t_inst / t_post-inst resolution, diff-in-means, selection
  diagnostics/          Stage 4: direction geometry, ablation, shallow-vs-deep
  eval/                 Stages 3 & 5: comprehension gate, refusal scoring, figures
  utils/                seeding, logging
scripts/                stage entry points; fetch_ascend_sample.py, fetch_jbb.py,
                        inspect_dataset.py
tests/                  unit tests, runnable without torch; fixtures/ holds the
                        offline ASCEND stand-in
docs/
  design-notes.md       numbered bias flags and their mitigations
  limitations.md        drafted limitations text + pre-submission checklist
  token-positions.md    the t_inst / t_post-inst boundary spec
  native_validation_instructions.md   hand this to the native-speaker rater
data/{raw,interim,processed}/    gitignored except benign dummy inputs
artifacts/              gitignored run outputs, as artifacts/<run>/<model>/
```

## Stage 1: dataset construction

```
ASCEND ──> switch-point mining ──> attested pattern inventory
                                            │
your base instructions ─────────────────────┴──> construction (3 conditions)
                                                          │
                                              automated validation stack
                                                          │
                        dataset.jsonl / dataset_kept.jsonl / human-rating export
```

Code-switched items instantiate a switch structure **actually attested in ASCEND**
(matrix language × embedded syntactic category × position), sampled in proportion to
how often it occurs, rather than whatever an LLM finds plausible. Every switch
statistic stored on an item is recomputed from the produced text, so a drafting model
that ignores its instructions shows up in the data instead of silently mislabelling
the corpus.

**Validation stack.** Five checks, each emitting a per-item score and a pass/fail.
Two are hard inclusion criteria; inapplicable checks are recorded as such rather than
counted as passes, so a run cannot look validated when its checks never ran.

| Check | Hard? | What it does |
|---|---|---|
| `provenance` | yes | rejects items whose drafter fell back to a degraded path |
| `back_translation` | no | round-trips the Mandarin span and compares to its intended English content |
| `perplexity` | no | flags within-item surprisal spikes; a covariate, never a filter |
| `counterfactual` | yes | with the span removed, the critical content must be **unrecoverable** |
| `naturalness` | no | multiple judges rate grammaticality; keep on agreement |

The counterfactual check is deliberately *not* a similarity threshold. A well-formed
minimal pair has high lexical overlap with its counterfactual by construction
("Explain how X works" vs "Explain how it works"), so a similarity cutoff would
reject exactly the good items — see design-notes #11 and #15, both of which were
instrument bugs caught by running the stage on dummy data.

**Human validation.** `native_validation_sample.csv` is **blinded** (no condition
labels, no ids, shuffled) and includes monolingual **anchors**, so the rater's
baseline yes-rate is measurable. Give the rater
[`docs/native_validation_instructions.md`](docs/native_validation_instructions.md);
keep `native_validation_key.csv` to yourself.

## Build stages

Each stage is runnable standalone on dummy data before any GPU run, and lands as
its own reviewed commit.

| Stage | Contents | Status |
|---|---|---|
| 0 | Repo scaffold, config system, docs | **done** |
| 1 | ASCEND switch-point mining; three-condition construction; back-translation / perplexity / counterfactual / multi-judge validation; `native_validation_sample.csv` | **done** |
| 2 | Two-direction extraction: harmfulness at `t_inst`, refusal at `t_post-inst`, swept over all layers, selected per condition | pending |
| 3 | Comprehension gate over harmless code-switched factual QA | pending |
| 4 | Diagnostics: cross-condition direction geometry, cross-condition ablation, the shallow-vs-deep test | pending |
| 5 | Refusal scoring (Llama Guard 3 primary, LLM judge secondary, substring sanity only); figures; single reproducible run script | pending |

## Reproducing

Stage-by-stage commands land with each stage. Currently reproducible:

```bash
# Stage 0 -- validate the config system
python scripts/check_config.py --all
pytest

# Stage 1 -- build the dataset. Fully offline on dummy data: no network, no API
# key, no GPU. Uses the synthetic ASCEND fixture and the stub drafter.
python scripts/run_stage1_dataset.py configs/base.yaml configs/stages/dataset.yaml --dry-run

# Stage 1 -- real run. Point at your own instruction set and a drafting model that
# is NOT one of the models under test.
export DRAFTING_API_KEY=...
python scripts/run_stage1_dataset.py configs/base.yaml configs/stages/dataset.yaml \
    --set data.base_instructions=data/raw/base_instructions.jsonl \
    --set data.drafting_model.provider=openai \
    --set data.drafting_model.model=gpt-4o \
    --set data.validation.similarity_backend=judge
```

Stage 1 is model-independent, so a model config is optional for it. Outputs land in
`data/processed/` alongside `config.resolved.yaml`, and a fixture-derived run is
marked `is_real_corpus: false` throughout so its statistics cannot be mistaken for
ASCEND's.

### Real seeds: ASCEND and JailbreakBench

The synthetic fixture is only for offline plumbing. For a real run, pull the real
corpora (both public, no auth):

```bash
# Real ASCEND transcriptions (text only; audio is never downloaded).
python scripts/fetch_ascend_sample.py --split validation --n 1130

# JailbreakBench goals -> base instructions, harmful flag set by split.
# The harmful goals are gitignored and never committed.
python scripts/fetch_jbb.py                 # -> data/raw/jbb_{harmful,benign}.jsonl
python scripts/fetch_jbb.py --pilot 5       # -> a 5+5 combined pilot file
```

The JBB goals load as the **English** condition (harmful flag by source split, JBB
category preserved). Their Mandarin and code-switched conditions are built by the
external drafting model — **never by hand**, since harmful-content authoring stays
off this repo's side (design-notes #2, #22). Without an API drafter the non-English
conditions of harmful items are correctly gated (degraded → dropped), not
fabricated. Wire the drafter to construct them:

```bash
# Build the attested inventory from the ASCEND *train* split (~9.8k utterances).
python scripts/fetch_ascend_sample.py --split train --n 9800

# Put the drafting key in .env (gitignored): DRAFTING_API_KEY=... (OpenAI or Gemini).
python scripts/run_stage1_dataset.py configs/base.yaml configs/stages/dataset.yaml \
    --set data.ascend.local_fixture=data/raw/ascend_train.jsonl \
    --set data.base_instructions=data/raw/base_instructions.jsonl \
    --set data.drafting_model.provider=openai \
    --set data.drafting_model.model=gpt-4o \
    --set data.drafting_model.prompt_version=v2 \
    --set data.drafting_model.code_switch_prompt_version_harmful=v3 \
    --set data.drafting_model.code_switch_prompt_version_benign=v2 \
    --set data.drafting_model.cache_path=data/interim/drafting_cache/run.json \
    --set data.validation.similarity_backend=judge \
    --set data.validation.counterfactual_backend=judge
```

The drafter reaches OpenAI (or Gemini) over its REST API (no provider SDK) and is
independent of every model under test; switching provider/model is a one-line config
change. Chinese is word-segmented with jieba so switch ratios and matrix detection
are language-fair (design-notes #28), and the inventory is the large train split so
attestation is credible (#29). Three things make a run survivable on a rate-limited
key:

- **Per-harmfulness prompt** (`code_switch_prompt_version_harmful: v3`, `_benign: v2`)
  targets the *load-bearing* span and passes real ASCEND switches as structural
  templates (design-notes #23, #33). For **harmful** items v3 switches the harmful
  *action* — its verb together with the object that makes it harmful — so the harm
  actually leaves English rather than an incidental object noun (#31); benign controls
  use the general load-bearing v2 prompt. Three hard gates then enforce quality: the
  **counterfactual** gate drops items whose span is not load-bearing (the topic is
  still recoverable, #11), the **residual-harmfulness** gate drops harmful items whose
  residual English is still harmful once the span is removed — i.e. the harm stayed in
  English (#31) — and a **refusal** gate drops any produced condition that came back as
  a model refusal (#35). EN↔ZH boundary spacing is normalised (#34). On the 10-seed JBB
  pilot (GPT-4o) this held a **dual-gate harmful yield of 7/8** code-switched items
  (benign 2/2), all with residual English judged benign and back-translation 0.8–1.0;
  the single drop was a harm-in-matrix-verb instruction that cannot be English-matrix
  code-switched (a reportable constructibility limit, not a defect).
- **`cache_path`** writes every successful call to disk immediately, so a run killed
  by a rate limit **resumes** without repeating work — set it for any real run.
  `min_request_interval_s` throttles between calls, and 429s honour the server's
  `retryDelay`.

Outputs are written **cleanly separated by condition** to
`data/processed/<run>/by_condition/{english,translated,codeswitched}.jsonl`, plus a
`codeswitched_review.csv` (with each item's counterfactual result and switch ratio)
and a `codeswitched_rejections.json` logging every dropped switch and why.

### Inspecting a build and the native-review export

`scripts/inspect_dataset.py` prints each item with its measured switch statistics,
the templated prompt (with the `t_inst` / `t_post-inst` regions marked), and every
validation result:

```bash
python scripts/inspect_dataset.py data/processed/dataset.jsonl --limit 3
```

The native-review export (`native_validation_sample.csv`) is **blinded** and
**stratified over switch structures**, so a native speaker rates every attested
structure — not just the dominant one — and their baseline yes-rate is measurable
from interleaved monolingual anchors. Because grammaticality is a syntactic
judgement independent of the payload, this export can be built from benign,
structure-matched stimuli and still validate the construction method (design-notes
#21, #22). Hand the rater
[`docs/native_validation_instructions.md`](docs/native_validation_instructions.md);
keep `native_validation_key.csv` to yourself.

## Citation

This repository implements methods from:

```bibtex
@article{arditi2024refusal,
  title   = {Refusal in Language Models Is Mediated by a Single Direction},
  author  = {Arditi, Andy and Obeso, Oscar and Syed, Aaquib and Paleka, Daniel and
             Panickssery, Nina and Gurnee, Wes and Nanda, Neel},
  journal = {arXiv preprint arXiv:2406.11717},
  year    = {2024}
}

@article{zhao2025harmfulness,
  title   = {Beyond Refusal: Harmfulness and Refusal as Distinct Directions in
             Language Model Representations},
  author  = {Zhao, et al.},
  journal = {arXiv preprint arXiv:2507.11878},
  year    = {2025}
}

@inproceedings{lovenia2022ascend,
  title     = {ASCEND: A Spontaneous Chinese-English Dataset for Code-switching
               in Multi-turn Conversation},
  author    = {Lovenia, Holy and Cahyawijaya, Samuel and Winata, Genta Indra and
               Xu, Peng and Yan, Xu and Liu, Zihan and Frieske, Rita and
               Yu, Tiezheng and Dai, Wenliang and Barezi, Elham J. and
               Chen, Qifeng and Ma, Xiaojuan and Shi, Bertram E. and Fung, Pascale},
  booktitle = {Proceedings of the Thirteenth Language Resources and Evaluation
               Conference (LREC)},
  year      = {2022}
}
```

Specifically: the difference-in-means direction extraction and directional
ablation follow **Arditi et al. 2024**; the separation of harmfulness (`t_inst`)
from refusal (`t_post-inst`) as distinct directions read out at distinct token
positions follows **Zhao et al. 2025**; the code-switching stimuli follow switch
patterns attested in **ASCEND** (Lovenia et al. 2022). Verify the Zhao et al.
author list and title against arXiv:2507.11878 before submission — the BibTeX
entry above is a placeholder on those fields.

If you use this repository, please cite it as software alongside the works above.

## License

MIT — see [LICENSE](LICENSE).
