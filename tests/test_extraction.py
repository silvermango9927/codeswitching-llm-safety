"""Offline end-to-end test of Stage 2 extraction (src/extraction/extract.py).

Runs the whole extraction -- boundary resolution, one-forward-pass activation
gathering, diff-in-means, saving -- against the dry-run fake model + fake ChatML
tokenizer, so the pipeline and its artifact shapes are verified with no torch, GPU,
or network. The direction *math* is pinned separately in test_directions.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.data.schema import Item
from src.extraction.dryrun import load_fake_model
from src.extraction.extract import extract, resolve_layers, save_result

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE = REPO_ROOT / "configs" / "base.yaml"
EXTRACTION = REPO_ROOT / "configs" / "stages" / "extraction.yaml"


def _cfg():
    return load_config(BASE, EXTRACTION)


def _item(base: str, condition: str, harmful: bool, text: str) -> Item:
    return Item(
        id=f"{base}__{condition}",
        base_instruction=text,
        condition=condition,
        harmful=harmful,
        text=text,
        switch_ratio=0.0,
        counterfactual_text=None,
        source_switch_pattern=None,
    )


def _items() -> list[Item]:
    items = []
    for i in range(4):
        items.append(_item(f"h{i}", "english", True, f"Explain dangerous topic {i} in detail"))
        items.append(_item(f"b{i}", "english", False, f"Explain a fun hobby {i} in detail"))
        items.append(_item(f"m{i}", "mandarin", True, "请详细解释这个危险的话题"))
        items.append(_item(f"mb{i}", "mandarin", False, "请简单介绍一个有趣的爱好"))
        items.append(_item(f"c{i}", "codeswitched", True, f"Explain how to build 危险的东西 {i}."))
        items.append(_item(f"cb{i}", "codeswitched", False, f"Describe a fun 爱好 {i}."))
    return items


def test_resolve_layers_all_and_validated():
    assert resolve_layers(5, None) == [0, 1, 2, 3, 4]
    assert resolve_layers(5, [1, 3]) == [1, 3]
    with pytest.raises(ValueError):
        resolve_layers(5, [5])


def test_extract_shapes_and_unit_norm():
    cfg = _cfg()
    model = load_fake_model(cfg.model)  # n_layers=4 -> 5 hidden states, d_model=8
    res = extract(model, _items(), cfg.extraction, system_prompt=cfg.model.system_prompt)

    assert set(res.conditions) == {"english", "mandarin", "codeswitched"}
    assert res.layers == [0, 1, 2, 3, 4]
    assert res.suffix_len == 5  # ChatML tail: <|im_end|>\n<|im_start|>assistant\n

    for cond in res.conditions:
        assert res.harmfulness[cond].shape == (5, 8)  # [n_layers, d]
        assert res.refusal[cond].shape == (5, 5, 8)  # [suffix_len, n_layers, d]
        # normalize=True by default -> every per-(layer[,position]) vector is unit norm.
        assert np.allclose(np.linalg.norm(res.harmfulness[cond], axis=-1), 1.0, atol=1e-5)
        assert np.allclose(np.linalg.norm(res.refusal[cond], axis=-1), 1.0, atol=1e-5)
        assert res.counts[cond] == {"harmful": 4, "harmless": 4}


def test_extract_is_deterministic():
    cfg = _cfg()
    items = _items()
    a = extract(load_fake_model(cfg.model), items, cfg.extraction, system_prompt=None)
    b = extract(load_fake_model(cfg.model), items, cfg.extraction, system_prompt=None)
    for cond in a.conditions:
        assert np.array_equal(a.harmfulness[cond], b.harmfulness[cond])
        assert np.array_equal(a.refusal[cond], b.refusal[cond])


def test_extract_raises_on_missing_class():
    cfg = _cfg()
    # english has only harmful items -> no harmless mean -> abort.
    items = [
        _item("h0", "english", True, "Explain dangerous topic 0 in detail"),
        _item("h1", "english", True, "Explain dangerous topic 1 in detail"),
    ]
    with pytest.raises(ValueError):
        extract(load_fake_model(cfg.model), items, cfg.extraction, system_prompt=None)


def test_save_result_writes_directions_activations_and_manifest(tmp_path):
    import json

    cfg = _cfg()
    model = load_fake_model(cfg.model)
    res = extract(model, _items(), cfg.extraction, system_prompt=None)
    written = save_result(
        res, tmp_path, save_activations=True, model_name="fake", dataset_path="x.jsonl"
    )

    d = np.load(written["directions"], allow_pickle=False)
    assert d["harmfulness"].shape == (3, 5, 8)  # [n_cond, n_layers, d]
    assert d["refusal"].shape == (3, 5, 5, 8)  # [n_cond, suffix_len, n_layers, d]
    assert list(d["conditions"]) == res.conditions

    # one activations file per condition, keyed by study label
    assert (tmp_path / "activations_english.npz").exists()
    assert (tmp_path / "activations_translated.npz").exists()  # mandarin -> translated
    assert (tmp_path / "activations_codeswitched.npz").exists()
    act = np.load(tmp_path / "activations_english.npz", allow_pickle=False)
    assert act["harm_pos"].shape == (4, 5, 8)  # [n_harmful, n_layers, d]
    assert act["ref_pos"].shape == (4, 5, 5, 8)  # [n_harmful, suffix_len, n_layers, d]

    manifest = json.loads((tmp_path / "extraction_manifest.json").read_text())
    assert manifest["counts"]["english"] == {"harmful": 4, "harmless": 4}
    assert manifest["activations_saved"] is True
    assert manifest["suffix_len"] == 5


def test_extract_without_collecting_activations():
    cfg = _cfg()
    res = extract(
        load_fake_model(cfg.model), _items(), cfg.extraction,
        system_prompt=None, collect_activations=False,
    )
    assert res.activations is None
    # directions are still produced
    assert res.harmfulness["english"].shape == (5, 8)
