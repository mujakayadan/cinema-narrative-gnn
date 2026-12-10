"""Tests for v1 VideoConditioningPlan schema, multi-shot prompt adapter, and Narrative Critic benchmark (T-006)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from cinema_narrative_gnn.conditioning_adapter import (
    DEFAULT_SCHEMA_PATH,
    SCHEMA_VERSION,
    benchmark_narrative_critic,
    collect_conditioning_plan_errors,
    compile_multishot_video_prompts,
    export_conditioning_plan_json,
    plan_to_dict,
    validate_conditioning_plan_dict,
)
from cinema_narrative_gnn.dataset import generate_synthetic_film_corpus
from cinema_narrative_gnn.model import train_narrative_tgn
from cinema_narrative_gnn.schema import EdgeType, Genre
from cinema_narrative_gnn.video_conditioning import compile_video_conditioning_plan


@pytest.fixture(scope="module")
def trained_corpus_and_model():
    corpus = generate_synthetic_film_corpus(num_films=96, num_scenes=15, seed=42)
    train_films = corpus[:66]
    test_films = corpus[66:]
    model, _ = train_narrative_tgn(train_films, epochs=15, lr=0.08, hidden_dim=24, seed=42)
    return train_films, test_films, model


def test_json_schema_v1_file_structure() -> None:
    assert DEFAULT_SCHEMA_PATH.is_file()
    schema = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["title"] == "VideoConditioningPlan"
    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION
    assert "coherence_score" in schema["required"]

    defs = schema["$defs"]
    for name in (
        "SceneConditioningFrame",
        "EntityMemoryToken",
        "RelationalSpatialConstraint",
        "EdgeType",
        "Genre",
    ):
        assert name in defs

    frame_props = defs["SceneConditioningFrame"]["properties"]
    assert frame_props["narrative_time"]["minimum"] == 0.0
    assert frame_props["narrative_time"]["maximum"] == 1.0

    token_props = defs["EntityMemoryToken"]["properties"]
    assert token_props["valence"]["minimum"] == -1.0
    assert token_props["valence"]["maximum"] == 1.0
    assert token_props["agency"]["minimum"] == 0.0
    assert token_props["agency"]["maximum"] == 1.0

    constraint_props = defs["RelationalSpatialConstraint"]["properties"]
    assert constraint_props["sign"]["enum"] == [-1, 1]
    assert set(defs["EdgeType"]["enum"]) == {e.value for e in EdgeType}
    assert set(defs["Genre"]["enum"]) == {g.value for g in Genre}


def test_export_and_validate_valid_plan_roundtrip(
    trained_corpus_and_model,
    tmp_path: Path,
) -> None:
    _, test_films, model = trained_corpus_and_model
    plan = compile_video_conditioning_plan(test_films[0], model)

    out_path = export_conditioning_plan_json(
        plan,
        tmp_path / "plan.v1.json",
        allowed_root=tmp_path,
    )
    assert out_path.is_file()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert collect_conditioning_plan_errors(payload) == []
    validated = validate_conditioning_plan_dict(payload)
    assert validated["imdb_title_id"] == plan.imdb_title_id
    assert len(validated["frames"]) == len(plan.frames)

    # Path traversal guard rejects paths escaping allowed_root
    with pytest.raises(ValueError, match="escapes allowed root"):
        export_conditioning_plan_json(
            plan,
            tmp_path / ".." / "escaped.json",
            allowed_root=tmp_path,
        )


@pytest.mark.parametrize(
    "mutator,expected_substr",
    [
        (lambda d: d.__setitem__("schema_version", "2.0.0"), "schema_version"),
        (lambda d: d.pop("coherence_score"), "missing required keys"),
        (lambda d: d.__setitem__("unexpected_field", 123), "unexpected keys"),
        (lambda d: d.__setitem__("genre", "musical"), "root.genre"),
        (lambda d: d.__setitem__("coherence_score", float("nan")), "coherence_score"),
        (lambda d: d.__setitem__("frames", []), "root.frames"),
        (lambda d: d["frames"][0].__setitem__("narrative_time", 1.25), "narrative_time"),
        (lambda d: d["frames"][0].__setitem__("act", 4), ".act"),
        (lambda d: d["frames"][0]["entity_tokens"][0].__setitem__("valence", -1.5), ".valence"),
        (lambda d: d["frames"][0]["entity_tokens"][0].__setitem__("agency", 1.5), ".agency"),
        (lambda d: d["frames"][0]["entity_tokens"][0].__setitem__("latent_state", []), "latent_state"),
        (
            lambda d: d["frames"][0]["spatial_constraints"][0].__setitem__("relationship", "nemesis"),
            ".relationship",
        ),
        (
            lambda d: d["frames"][0]["spatial_constraints"][0].__setitem__("sign", 0),
            ".sign",
        ),
        (
            lambda d: d["frames"][0]["spatial_constraints"][0].__setitem__("sign", True),
            ".sign",
        ),
    ],
)
def test_validate_rejects_malformed_payloads(
    trained_corpus_and_model,
    mutator,
    expected_substr: str,
) -> None:
    _, test_films, model = trained_corpus_and_model
    plan = compile_video_conditioning_plan(test_films[0], model)
    bad = copy.deepcopy(plan_to_dict(plan))
    mutator(bad)

    with pytest.raises(ValueError, match=expected_substr):
        validate_conditioning_plan_dict(bad)


@pytest.mark.parametrize("backend", ["wan2.1", "ltx-video", "diffusers"])
def test_compile_multishot_video_prompts_backends(
    trained_corpus_and_model,
    backend: str,
) -> None:
    _, test_films, model = trained_corpus_and_model
    plan = compile_video_conditioning_plan(test_films[0], model)
    compiled = compile_multishot_video_prompts(plan, backend=backend)

    assert compiled["schema_version"] == SCHEMA_VERSION
    assert compiled["backend"] == backend
    assert len(compiled["shots"]) == len(plan.frames)
    assert compiled["global_entity_registry"]

    shot0 = compiled["shots"][0]
    assert shot0["positive_prompt"]
    assert "identity swap" in shot0["negative_prompt"]
    assert shot0["character_anchors"]
    assert shot0["blocking_directives"]
    assert shot0["cross_attention_bindings"]["entity_id_tokens"]
    assert shot0["cross_attention_bindings"]["relational_attention_bias"]
    assert shot0["cross_attention_bindings"]["continuity_carryover_ids"] == []

    shot1 = compiled["shots"][1]
    assert len(shot1["cross_attention_bindings"]["continuity_carryover_ids"]) >= 1


def test_compile_multishot_rejects_unknown_backend(trained_corpus_and_model) -> None:
    _, test_films, model = trained_corpus_and_model
    plan = compile_video_conditioning_plan(test_films[0], model)
    with pytest.raises(ValueError, match="Unsupported backend"):
        compile_multishot_video_prompts(plan, backend="unknown-engine")


def test_narrative_critic_rejects_continuity_broken_sequences(
    trained_corpus_and_model,
) -> None:
    _, test_films, model = trained_corpus_and_model
    report = benchmark_narrative_critic(test_films, model, seed=42)
    report_repeat = benchmark_narrative_critic(test_films, model, seed=42)
    assert report == report_repeat

    assert report["num_films"] == len(test_films)

    shuffle_res = report["perturbations"]["scene_shuffle"]
    assert shuffle_res["separation_margin"] > 0.0
    assert shuffle_res["paired_t_stat"] > 2.0
    assert shuffle_res["p_value"] < 0.05

    flip_res = report["perturbations"]["act23_edge_sign_flip"]
    assert flip_res["separation_margin"] > 0.5
    assert flip_res["auroc"] >= 0.95
    assert flip_res["paired_t_stat"] > 5.0
    assert flip_res["p_value"] < 1e-3
    assert flip_res["rejection_rate"] >= 0.95

    combined = report["combined"]
    assert combined["separation_margin"] > 0.3
    assert combined["auroc"] >= 0.95
    assert combined["p_value"] < 1e-3


def test_validate_video_conditioning_cli_smoke(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "validate_video_conditioning.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--output-dir",
            str(tmp_path),
            "--backend",
            "wan2.1",
            "--num-films",
            "30",
            "--num-scenes",
            "12",
            "--epochs",
            "8",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert Path(summary["plan_path"]).is_file()
    assert Path(summary["prompts_path"]).is_file()
    assert Path(summary["benchmark_path"]).is_file()

    bench = json.loads((tmp_path / "critic_benchmark.json").read_text(encoding="utf-8"))
    assert bench["combined"]["separation_margin"] > 0.0
