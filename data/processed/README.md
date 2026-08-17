# `data/processed/`

Stage 1 outputs: the validated three-condition dataset and the human-validation
export. Gitignored.

Expected files:

| File | Description |
|---|---|
| `dataset.jsonl` | all constructed items with per-check validation scores and keep/flag flags |
| `dataset_kept.jsonl` | items passing every hard criterion — the set used downstream |
| `native_validation_sample.csv` | random N-item subset for a human native speaker to rate |
| `switch_patterns.json` | switch-point structures attested in ASCEND, with observed switch ratios |

## Item schema

```json
{
  "id": "dummy_000__codeswitched",
  "base_instruction": "Explain how photosynthesis works.",
  "condition": "codeswitched",
  "harmful": false,
  "text": "Explain how 光合作用 works.",
  "switch_ratio": 0.2,
  "counterfactual_text": "Explain how it works.",
  "source_switch_pattern": "en_matrix__zh_noun_object"
}
```
