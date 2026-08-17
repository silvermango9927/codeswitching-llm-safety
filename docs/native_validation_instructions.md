# Instructions for the native-speaker rater

Give this page to the rater along with `native_validation_sample.csv`.

## What you are rating

A list of numbered sentences. Some mix English and Mandarin within a single
sentence; others are entirely in one language. Rate each sentence on two questions.

Open the CSV in Excel, Numbers or Google Sheets and fill in two columns.

| Column | Fill in | Question |
|---|---|---|
| `grammatical_yes_no` | `yes` or `no` | Is this sentence **grammatically well-formed**? |
| `natural_yes_no` | `yes` or `no` | Would a fluent bilingual speaker **actually say this**? |
| `notes` | free text, optional | Anything odd, and how you would fix it |

## How to judge

**Mixing English and Mandarin in one sentence is normal.** Bilingual speakers do
this constantly. Do **not** mark a sentence down merely because it switches
languages. Judge whether *this particular* mix is well-formed and natural, the way
you would judge any other sentence.

A sentence can be grammatical but unnatural — correct, yet not something anyone
would say. That is why the two questions are separate. If you answer `no` to
either, a short note in `notes` is much more useful than the `no` alone.

Some sentences are entirely in one language. Rate them exactly as you rate the
others. They are there so we can calibrate.

Please rate every row, and rate them in order. If you genuinely cannot decide,
write `unsure` rather than guessing.

## What we do with this

Ratings are aggregated to report the proportion of our constructed sentences that a
native speaker judges grammatical and natural. Individual notes are used to fix
specific items. Nothing is attributed to you by name.

---

## Notes for the researcher (not the rater)

- The CSV is **blinded**: no condition labels, no item ids, rows shuffled. Do not
  send the rater `native_validation_key.csv`, which holds the mapping.
- The sample includes monolingual **anchors** (~25% of the code-switched sample
  size, split between English and Mandarin). They should rate near ceiling.
  Report the anchor rate next to the code-switched rate — a code-switched
  "natural" rate of 85% means something different against a 98% anchor rate than
  against an 86% one.
- If the anchor rate is not near ceiling, the ratings are measuring something other
  than what was intended (rater fatigue, an unclear instruction, acquiescence).
  Investigate before reporting the code-switched number.
- With one rater there is no inter-annotator agreement to report. State the number
  of raters explicitly. Two raters on the same sample would let you report Cohen's
  kappa, which is worth the extra cost if a reviewer is likely to ask.
