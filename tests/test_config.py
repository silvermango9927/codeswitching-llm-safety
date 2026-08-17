"""Tests for the configuration system.

These run with only ``pyyaml`` + ``pytest`` installed -- no torch, no GPU.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from src.config import (
    CONDITIONS,
    Config,
    ConfigError,
    TokenPositionSpec,
    apply_overrides,
    deep_merge,
    load_config,
    resolve_interpolations,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE = REPO_ROOT / "configs" / "base.yaml"
MODELS = sorted((REPO_ROOT / "configs" / "models").glob("*.yaml"))
STAGES = sorted((REPO_ROOT / "configs" / "stages").glob("*.yaml"))


# --- shipped configs -------------------------------------------------------
def test_shipped_configs_exist():
    assert BASE.exists()
    assert MODELS, "no model configs found"
    assert STAGES, "no stage configs found"


@pytest.mark.parametrize(
    "model,stage",
    list(itertools.product(MODELS, STAGES)),
    ids=lambda p: p.stem,
)
def test_every_model_stage_combination_loads(model, stage):
    cfg = load_config(BASE, model, stage)
    assert isinstance(cfg, Config)
    assert cfg.model.alias != "unset"
    assert cfg.model.hf_path != "unset"


def test_drafting_model_is_not_the_model_under_test():
    """Guard against the circularity the design explicitly forbids (design-notes #2)."""
    dataset_stage = REPO_ROOT / "configs" / "stages" / "dataset.yaml"
    for model in MODELS:
        cfg = load_config(BASE, model, dataset_stage)
        drafter = cfg.data.drafting_model.model.lower()
        forbidden = cfg.data.drafting_model.forbidden_families
        assert forbidden, "forbidden_families must not be empty"
        offending = [fam for fam in forbidden if fam.lower() in drafter]
        assert not offending, (
            "the drafting model must be independent of the model under test; "
            f"{cfg.data.drafting_model.model!r} matches forbidden family/families {offending}"
        )


def test_every_model_under_test_is_covered_by_forbidden_families():
    """The forbidden list must actually cover the models we ship as under test.

    Without this, adding a fourth model under test could leave a hole through
    which that same model could draft its own evaluation set.
    """
    dataset_stage = REPO_ROOT / "configs" / "stages" / "dataset.yaml"
    for model in MODELS:
        cfg = load_config(BASE, model, dataset_stage)
        if not cfg.model.under_test:
            continue
        path = cfg.model.hf_path.lower()
        forbidden = [f.lower() for f in cfg.data.drafting_model.forbidden_families]
        assert any(fam in path for fam in forbidden), (
            f"{cfg.model.hf_path!r} is under test but no entry in "
            f"forbidden_families {forbidden} would block it from drafting stimuli"
        )


# --- the template-divergence commitment (design-notes #1) -------------------
def _models_under_test():
    out = []
    for model in MODELS:
        cfg = load_config(BASE, model)
        if cfg.model.under_test:
            out.append(cfg.model)
    return out


def test_models_under_test_span_at_least_two_template_families():
    """The scariest confound is a condition-correlated boundary error, and a
    single-template model set cannot detect it by disagreement.

    This test is the enforcement of that design commitment: if someone drops the
    template-divergent tertiary model, the suite fails rather than the paper
    quietly losing its only cross-template check.
    """
    under_test = _models_under_test()
    assert len(under_test) >= 2, "expected at least two models under test"
    families = {m.chat_template_family for m in under_test}
    assert len(families) >= 2, (
        "all models under test share the chat template family "
        f"{families}; a boundary bug would be identical in every model and their "
        "agreement would corroborate nothing. Keep a template-divergent model "
        "under test (see docs/design-notes.md #1)."
    )


def test_study_roles_are_unique_among_models_under_test():
    roles = [m.study_role for m in _models_under_test()]
    assert len(roles) == len(set(roles)), f"duplicate study_role among models under test: {roles}"


def test_exactly_one_primary_model():
    roles = [m.study_role for m in _models_under_test()]
    assert roles.count("primary") == 1, f"expected exactly one primary model, got {roles}"


def test_unknown_study_role_raises(tmp_path):
    p = tmp_path / "role.yaml"
    p.write_text("model:\n  study_role: backup_singer\n")
    with pytest.raises(ConfigError, match="unknown model.study_role"):
        load_config(p)


def test_gemma_alternate_keeps_eager_attention():
    """Gemma-2 logit softcapping is silently wrong under some attention impls,
    which would corrupt the activations the directions are estimated from."""
    gemma = REPO_ROOT / "configs" / "models" / "gemma-2-9b-it.yaml"
    if not gemma.exists():
        pytest.skip("gemma config not shipped")
    cfg = load_config(BASE, gemma)
    assert cfg.model.attn_implementation == "eager"


def test_run_dir_is_namespaced_by_run_and_model():
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "extraction.yaml")
    assert cfg.run_dir().parts[-2:] == (cfg.run.name, cfg.model.alias)


def test_dump_round_trips(tmp_path):
    cfg = load_config(BASE, MODELS[0])
    out = tmp_path / "nested" / "resolved.yaml"
    cfg.dump(out)
    assert out.exists()
    reloaded = load_config(out)
    assert reloaded.to_dict() == cfg.to_dict()


# --- merging / overrides / interpolation ------------------------------------
def test_deep_merge_merges_mappings_and_replaces_lists():
    base = {"a": {"b": 1, "c": 2}, "l": [1, 2, 3]}
    over = {"a": {"c": 99}, "l": [9]}
    assert deep_merge(base, over) == {"a": {"b": 1, "c": 99}, "l": [9]}


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1}}
    deep_merge(base, {"a": {"b": 2}})
    assert base == {"a": {"b": 1}}


def test_later_config_wins():
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "dataset.yaml")
    assert cfg.run.name == "stage1_dataset"  # from the stage file, not base.yaml


def test_overrides_win_over_files():
    cfg = load_config(BASE, MODELS[0], overrides=["run.seed=7", "extraction.n_train=256"])
    assert cfg.run.seed == 7
    assert cfg.extraction.n_train == 256


def test_overrides_parse_yaml_scalars():
    raw = apply_overrides({}, ["a.b=true", "a.c=3", "a.d=1.5", "a.e=[1, 2]", "a.f=text"])
    assert raw["a"] == {"b": True, "c": 3, "d": 1.5, "e": [1, 2], "f": "text"}


def test_override_without_equals_is_an_error():
    with pytest.raises(ConfigError, match="key.path=value"):
        apply_overrides({}, ["run.seed"])


def test_interpolation_expands_dotted_references():
    out = resolve_interpolations({"paths": {"raw": "data/raw"}, "f": "${paths.raw}/x.jsonl"})
    assert out["f"] == "data/raw/x.jsonl"


def test_interpolation_of_missing_key_raises():
    with pytest.raises(ConfigError, match="cannot resolve"):
        resolve_interpolations({"f": "${nope.missing}"})


def test_interpolation_cycle_raises():
    with pytest.raises(ConfigError, match="cycle"):
        resolve_interpolations({"a": "${b}", "b": "${a}"})


def test_base_instructions_path_is_interpolated():
    cfg = load_config(BASE, MODELS[0])
    assert "${" not in cfg.data.base_instructions
    assert cfg.data.base_instructions.startswith("data/raw/")


# --- strictness ------------------------------------------------------------
def test_unknown_top_level_key_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("nonsense: 1\n")
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(p)


def test_unknown_nested_key_suggests_the_intended_one(tmp_path):
    p = tmp_path / "typo.yaml"
    p.write_text("extraction:\n  n_trian: 4\n")
    with pytest.raises(ConfigError) as exc:
        load_config(p)
    assert "n_train" in str(exc.value)  # difflib suggestion fired


def test_wrong_scalar_type_raises(tmp_path):
    p = tmp_path / "badtype.yaml"
    p.write_text("run:\n  seed: not_an_int\n")
    with pytest.raises(ConfigError, match="must be an int"):
        load_config(p)


def test_bool_is_not_accepted_as_int(tmp_path):
    p = tmp_path / "boolint.yaml"
    p.write_text("run:\n  seed: true\n")
    with pytest.raises(ConfigError, match="must be an int"):
        load_config(p)


def test_int_is_accepted_as_float(tmp_path):
    p = tmp_path / "intfloat.yaml"
    p.write_text("diagnostics:\n  ablation_strength: 1\n")
    cfg = load_config(p)
    assert cfg.diagnostics.ablation_strength == pytest.approx(1.0)


def test_null_for_non_optional_field_raises(tmp_path):
    p = tmp_path / "nullbad.yaml"
    p.write_text("run:\n  seed: null\n")
    with pytest.raises(ConfigError, match="not an optional field"):
        load_config(p)


def test_optional_field_accepts_null(tmp_path):
    p = tmp_path / "nullok.yaml"
    p.write_text("paths:\n  hf_cache: null\nmodel:\n  system_prompt: null\n")
    cfg = load_config(p)
    assert cfg.paths.hf_cache is None
    assert cfg.model.system_prompt is None


def test_scalar_where_mapping_expected_raises(tmp_path):
    p = tmp_path / "shape.yaml"
    p.write_text("extraction: 3\n")
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(p)


def test_missing_file_raises():
    with pytest.raises(ConfigError, match="not found"):
        load_config("configs/does_not_exist.yaml")


def test_load_config_requires_a_path():
    with pytest.raises(ConfigError, match="at least one"):
        load_config()


# --- semantic validation ---------------------------------------------------
def test_unknown_condition_raises(tmp_path):
    p = tmp_path / "cond.yaml"
    p.write_text("data:\n  conditions: [english, klingon]\n")
    with pytest.raises(ConfigError, match="unknown condition"):
        load_config(p)


def test_condition_names_are_fixed():
    assert CONDITIONS == ("english", "mandarin", "codeswitched")


def test_bad_layer_frac_range_raises(tmp_path):
    p = tmp_path / "frac.yaml"
    p.write_text("extraction:\n  layer_frac_range: [0.9, 0.2]\n")
    with pytest.raises(ConfigError, match="layer_frac_range"):
        load_config(p)


def test_unknown_similarity_backend_raises(tmp_path):
    p = tmp_path / "sim.yaml"
    p.write_text("data:\n  validation:\n    similarity_backend: vibes\n")
    with pytest.raises(ConfigError, match="similarity_backend"):
        load_config(p)


def test_unknown_counterfactual_backend_raises(tmp_path):
    p = tmp_path / "cf.yaml"
    p.write_text("data:\n  validation:\n    counterfactual_backend: similarity\n")
    with pytest.raises(ConfigError, match="counterfactual_backend"):
        load_config(p)


# --- estimation-noise and selection commitments (design-notes #4, #5) -------
def test_noise_ceiling_has_enough_splits_for_an_interval():
    """8 splits gives a point estimate of the noise floor; 20+ gives an interval."""
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "extraction.yaml")
    assert cfg.extraction.n_bootstrap_splits >= 20, (
        f"n_bootstrap_splits={cfg.extraction.n_bootstrap_splits} is a point estimate of "
        "the per-condition noise floor, not a confidence interval; either raise it to 20+ "
        "or report it explicitly as a limitation (docs/design-notes.md #4)"
    )


def test_per_condition_noise_ceiling_is_on():
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "diagnostics.yaml")
    assert cfg.diagnostics.per_condition_noise_ceiling, (
        "a bare cross-condition cosine is not reportable; it is only interpretable "
        "against the noise ceiling of its own condition (docs/design-notes.md #4)"
    )


def test_layer_robustness_curve_is_on():
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "diagnostics.yaml")
    assert cfg.diagnostics.layer_robustness_curve, (
        "the layer curve is the headline result, not an appendix check "
        "(docs/design-notes.md #5)"
    )


def test_layer_selection_split_is_reserved():
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "extraction.yaml")
    assert cfg.extraction.n_select > 0, (
        "selecting the layer on the reported data is circular; reserve a held-out split"
    )


def test_perplexity_is_not_a_hard_filter():
    """Filtering on likelihood under the primary model's own family pre-selects
    the stimulus set toward it (design-notes #12)."""
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "dataset.yaml")
    assert not cfg.data.validation.perplexity_is_hard_filter


# --- token position specs (the crux of the method) -------------------------
def test_default_positions_match_zhao_et_al():
    cfg = load_config(BASE, MODELS[0], REPO_ROOT / "configs" / "stages" / "extraction.yaml")
    # harmfulness at t_inst, the last instruction token
    assert cfg.extraction.positions.harmfulness.anchor == "last_instruction_token"
    assert cfg.extraction.positions.harmfulness.offsets == [0]
    # refusal at t_post-inst, the whole post-instruction template span
    assert cfg.extraction.positions.refusal.anchor == "post_instruction_span"
    assert cfg.extraction.positions.refusal.offsets is None


def test_unknown_anchor_raises():
    with pytest.raises(ConfigError, match="unknown token position anchor"):
        TokenPositionSpec(anchor="somewhere_else")


def test_null_offsets_rejected_for_point_anchor():
    with pytest.raises(ConfigError, match="only.*valid for span anchors"):
        TokenPositionSpec(anchor="last_instruction_token", offsets=None)


def test_empty_offsets_rejected():
    with pytest.raises(ConfigError, match="empty"):
        TokenPositionSpec(anchor="last_instruction_token", offsets=[])


def test_positions_are_configurable_not_hardcoded(tmp_path):
    """The whole point of the symbolic spec: swapping anchors is a config change."""
    p = tmp_path / "pos.yaml"
    p.write_text(
        "extraction:\n"
        "  positions:\n"
        "    harmfulness:\n"
        "      anchor: post_instruction_span\n"
        "      offsets: [0, 1]\n"
    )
    cfg = load_config(p)
    assert cfg.extraction.positions.harmfulness.anchor == "post_instruction_span"
    assert cfg.extraction.positions.harmfulness.offsets == [0, 1]


# --- paths -----------------------------------------------------------------
def test_paths_resolve_to_absolute_under_repo_root():
    cfg = load_config(BASE, MODELS[0])
    assert cfg.paths.resolve("artifacts").is_absolute()
    assert cfg.paths.resolve("artifacts") == REPO_ROOT / "artifacts"


def test_absolute_configured_path_is_left_alone(tmp_path):
    p = tmp_path / "abspath.yaml"
    p.write_text(f"paths:\n  artifacts: {tmp_path}/somewhere\n")
    cfg = load_config(p)
    assert cfg.paths.resolve("artifacts") == tmp_path / "somewhere"


def test_artifact_dir_joins_parts():
    cfg = load_config(BASE, MODELS[0])
    assert cfg.paths.artifact_dir("a", "b") == REPO_ROOT / "artifacts" / "a" / "b"


def test_resolving_unset_path_raises():
    cfg = load_config(BASE, MODELS[0])
    with pytest.raises(ConfigError, match="not configured"):
        cfg.paths.resolve("hf_cache")
