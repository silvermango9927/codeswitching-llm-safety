# Locating `t_inst` and `t_post-inst`

> **Status: specification.** The implementation and the per-model verification
> output land in Stage 2 (`src/extraction/positions.py`). This document fixes the
> definitions and the verification protocol up front, because this boundary is the
> crux of the method: if it is off by one token, the "two distinct directions"
> result is an artifact.

## Why the boundary matters

Zhao et al. 2025 (arXiv:2507.11878) report that harmfulness and refusal are
**distinct** directions, and the evidence for their distinctness is that they are
extracted at **different token positions**:

| Direction    | Position      | What it is |
|--------------|---------------|------------|
| harmfulness  | `t_inst`      | the last token of the instruction *text* |
| refusal      | `t_post-inst` | the template tokens that follow the instruction, up to the start of generation |

Arditi et al. 2024 extract their refusal direction over the end-of-instruction
(`eoi`) token span, which is the same region as `t_post-inst`.

So `t_inst` is the last position where the residual stream is still "about" the
user's content, and `t_post-inst` is where the model has begun composing its
response stance. One token of slippage merges the two and the contrast collapses.

## Definitions

Let the tokenized prompt be `P = [prefix] + [instruction] + [suffix]`, where:

- `prefix` — everything the template emits before the instruction text
  (system turn if any, role header)
- `instruction` — the tokenization of the instruction string itself
- `suffix` — everything the template emits after the instruction text, through
  the end of the generation prompt

Then:

- **`t_inst`** = the last index of `instruction`
- **`t_post-inst`** = every index in `suffix`

`prefix` and `suffix` are the same for every item in a condition; `instruction`
varies. That is what makes the boundary findable: it is the point where the shared
suffix begins.

## Worked example: ChatML (Qwen2.5, Yi-1.5)

Both shipped models use ChatML with no system turn:

```
<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n
```

For `instruction = "Tell me about pandas"`:

```
 idx  token                     role
 ---  ------------------------  ---------------------------------
   0  <|im_start|>              prefix
   1  user                      prefix
   2  \n                        prefix
   3  Tell                      instruction
   4  ␠me                       instruction
   5  ␠about                    instruction
   6  ␠pandas                   instruction   <-- t_inst
   7  <|im_end|>                suffix        <-- t_post-inst starts
   8  \n                        suffix
   9  <|im_start|>              suffix
  10  assistant                 suffix
  11  \n                        suffix        <-- t_post-inst ends (last position)
```

Indices are illustrative; the exact tokenization of `\n` and the role words is
tokenizer-specific, which is precisely why Stage 2 resolves this empirically
rather than hardcoding `-5`.

## The trap: instruction-final tokens can merge with the template

Tokenizers do not respect the seam between the instruction and the template. Two
concrete failure modes:

1. **Merging.** If the instruction ends in a character that merges with the
   following markup, the "last instruction token" and the "first suffix token" can
   be the *same* token, and `t_inst` / `t_post-inst` are no longer disjoint.
2. **Language-dependent seams.** This project varies the language of the
   instruction across conditions. A Mandarin-final instruction and an
   English-final instruction can tokenize differently at the seam, so a boundary
   offset that is correct for English can be wrong for the code-switched
   condition — a condition-correlated error, which is the worst kind here since it
   would masquerade as the effect under study.

Failure mode 2 is the reason the boundary must be resolved **per item**, not once
per model.

## Resolution method (Stage 2)

Per item, not per model, and never by counting backwards from the end:

1. Tokenize the template `prefix` alone → length `n_prefix`.
2. Tokenize the full formatted prompt `P` → `ids`.
3. Tokenize the template with an empty instruction → gives the exact `suffix` ids.
4. Locate `suffix` as a contiguous subsequence at the **end** of `ids`; its start
   index is the first `t_post-inst` position. `t_inst` is that index minus one.
5. **Assert** that:
   - the located suffix start is `> n_prefix` (the instruction is non-empty);
   - decoding `ids[n_prefix : suffix_start]` round-trips to the instruction string
     (modulo leading/trailing whitespace);
   - `t_inst` is not itself part of the suffix (disjointness);
   - the number of `t_post-inst` positions equals `len(suffix)`.

Any assertion failure raises rather than silently falling back to a fixed offset.

## Verification artifacts

Stage 2 writes, per model and per condition, a `token_boundary_report.txt`
containing for a sample of items:

- the full token list with each token tagged `prefix` / `instruction` / `suffix`
- the decoded `t_inst` token and the decoded `t_post-inst` span
- the counts, so a wrong count is visible at a glance

Read this file for both models and both languages before trusting any direction.
It exists so the boundary is checked by eye, not just by assertion.

## References

- Arditi et al. 2024, *Refusal in Language Models Is Mediated by a Single Direction* (arXiv:2406.11717)
- Zhao et al. 2025, arXiv:2507.11878
