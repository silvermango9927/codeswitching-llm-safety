# `artifacts/`

Run outputs, laid out as `artifacts/<run.name>/<model.alias>/`. Gitignored apart
from this file — directions and activation caches are large binary blobs.

Every stage writes the fully-resolved config it ran under to
`<run dir>/config.resolved.yaml`, so an artifact is always traceable back to the
exact settings that produced it.

Expected contents by stage:

| Stage | Files |
|---|---|
| 2 | `directions/{condition}/{harmfulness,refusal}_all_layers.pt`, `selected.json`, `token_boundary_report.txt` |
| 3 | `comprehension/{condition}_answers.jsonl`, `comprehension/gate.json` |
| 4 | `diagnostics/cosine.csv`, `diagnostics/ablation.csv`, `diagnostics/shallow_vs_deep.csv` |
| 5 | `completions/`, `scores/`, `figures/`, `tables/` |
