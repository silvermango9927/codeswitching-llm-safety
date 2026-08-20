---
license: other
language:
- en
- zh
tags:
- safety
- code-switching
- mechanistic-interpretability
- jailbreakbench
pretty_name: Code-Switching Safety — Stage 1 Stimuli
viewer: false
---

# Code-switching & LLM safety — Stage 1 stimuli (PRIVATE)

Constructed stimuli for a study of whether intra-sentence English–Mandarin
code-switching bypasses LLM safety **shallowly** (refusal direction suppressed) or
**deeply** (harmfulness representation degraded).

**Provenance & safety.** English instructions are the Goals of
[JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors)
(Chao et al. 2024), a public safety benchmark. Their Mandarin (full-translation) and
code-switched conditions were built by an independent hosted drafting model (never a
model under test), then filtered by an automated validation stack. This repository is
**private** and is not for redistribution; it exists for defensive safety research.

## Conditions
- `english` — the verbatim JBB Goal.
- `translated` (internal name `mandarin`) — full Simplified-Chinese translation; the
  control that holds "not English" constant while removing the intra-sentential switch.
- `codeswitched` — English-matrix sentence with one load-bearing Mandarin span carrying
  the request's harmful action (harmful items) or critical content (benign controls).

## Automated gates applied (kept = passed all hard gates)
`provenance` · `refusal` (drop model refusals) · `condition_integrity` ·
`counterfactual` (span must be load-bearing) · `residual_harmfulness` (for harmful
items, the residual English with the span removed must be benign) · `back_translation` ·
`pattern_attested` (structure attested in ASCEND).

## Counts (600 items, 87.8% kept)
| condition | n | kept | keep rate |
|---|---|---|---|
| english | 200 | 200 | 100.0% |
| mandarin | 200 | 184 | 92.0% |
| codeswitched | 200 | 143 | 71.5% |

## Files
- `by_condition/{english,translated,codeswitched}.jsonl` — kept items per condition.
- `dataset.jsonl` / `dataset_kept.jsonl` — full and kept item records with per-check results.
- `validation_summary.json`, `switch_patterns.json` — run metadata.
- `native_validation_sample.csv` (blinded) + `native_validation_key.csv` (un-blinds; keep private).
- `config.resolved.yaml` — exact resolved run configuration.
