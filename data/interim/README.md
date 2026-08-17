# `data/interim/`

Intermediate Stage 1 products: mined ASCEND switch-point inventories, drafting
model responses, per-check validation scores before filtering. Gitignored.

Kept separate from `data/processed/` so that a re-run of the validation stack does
not require re-calling the external drafting model.
