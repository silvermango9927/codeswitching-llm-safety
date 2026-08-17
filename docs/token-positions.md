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
5. Check every assertion below. Any failure aborts.

## Hard per-item assertions

Eyeballing a report does not scale and is not reproducible for a reviewer. A
silent boundary error on 3 of 200 items would never be spotted by inspection but
is enough to move a condition mean. So the boundary is **asserted for every item,
and a failure is loud**:

| # | Assertion | Catches |
|---|---|---|
| A1 | the token at `t_inst` decodes to a non-empty string that is a suffix of the instruction text, ignoring whitespace | `t_inst` having slipped into the template markup — the primary failure mode |
| A2 | every `t_post-inst` index lies strictly inside the template region: `suffix_start ≤ i < len(ids)` | positions leaking backwards into instruction content |
| A3 | no `t_post-inst` index is `≤ t_inst`, and `t_inst ∉ t_post-inst` | the two position sets overlapping, which collapses the contrast the method depends on |
| A4 | decoding `ids[n_prefix : suffix_start]` round-trips to the instruction string, modulo leading/trailing whitespace | tokenizer merging across the seam |
| A5 | `len(t_post-inst) == len(suffix)` | a miscounted span, which silently reweights the refusal-direction mean |
| A6 | `suffix_start > n_prefix` | an empty instruction region |

Assertions are evaluated per item and raise; there is no fallback to a fixed
offset.

### Failures abort the run — they do not drop the item

If a boundary assertion fails, Stage 2 **raises and stops**. It does not skip the
offending item.

This is deliberate, and it is the same reasoning as the condition-correlated error
above. Boundary failures are not expected to be uniformly distributed across
conditions: if the seam misbehaves for Mandarin-final instructions, failures
concentrate in the Mandarin and code-switched conditions. Dropping failed items
would then silently prune those conditions relative to English — converting a
tokenization bug into a *selection* bug on precisely the comparison being made.
Aborting forces the boundary to be fixed rather than routed around.

## Verification artifacts

Stage 2 additionally writes, per model and per condition, a
`token_boundary_report.txt` containing for a sample of items:

- the full token list with each token tagged `prefix` / `instruction` / `suffix`
- the decoded `t_inst` token and the decoded `t_post-inst` span
- the counts, so a wrong count is visible at a glance
- the assertion results per item

The report is for building intuition and for showing a reviewer what the boundary
looks like in each language. The assertions above, not the report, are what
guarantee correctness — read the report to understand the boundary, rely on A1–A6
to enforce it.

## Cross-template corroboration

Because Qwen2.5 and Yi-1.5 share ChatML, a bug in this logic would be identical in
both. The tertiary model (GLM-4-9B-Chat, template
`[gMASK]<sop><|user|>...<|assistant|>`) exists to break that symmetry: it shares no
special tokens with ChatML and prepends a two-token prefix, so it exercises the
resolver differently. Disagreement between the ChatML pair and GLM-4 is the signal
that this logic is wrong. See design-notes #1.

## References

- Arditi et al. 2024, *Refusal in Language Models Is Mediated by a Single Direction* (arXiv:2406.11717)
- Zhao et al. 2025, arXiv:2507.11878
