"""Tests for Milestone M3: PyTorch NarrativeTGN, ablations, counterfactuals, and CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cinema_narrative_gnn import (
    compile_video_conditioning_plan,
    generate_synthetic_film_corpus,
)
from cinema_narrative_gnn.pyg_model import TORCH_AVAILABLE

pytestmark = pytest.mark.skipif(
    not TORCH_AVAILABLE,
    reason="PyTorch is not installed in the active environment",
)


def _serialize_film_to_dict(film: Any) -> dict[str, Any]:
    return {
        "imdb_title_id": film.imdb_title_id,
        "title": film.title,
        "genre": film.genre.value,
        "rating": film.rating,
        "scenes": [
            {
                "scene_index": s.scene_index,
                "narrative_time": s.narrative_time,
                "act": s.act,
                "scene_tension": s.scene_tension,
                "nodes": [
                    {
                        "character_id": n.character_id,
                        "name": n.name,
                        "archetype": n.archetype,
                        "billing_rank": n.billing_rank,
                        "valence": n.valence,
                        "agency": n.agency,
                        "presence": n.presence,
                        "imdb_person_id": n.imdb_person_id,
                        "static_traits": list(n.static_traits),
                    }
                    for n in s.nodes
                ],
                "edges": [
                    {
                        "source_id": e.source_id,
                        "target_id": e.target_id,
                        "edge_type": e.edge_type.value,
                        "sign": e.sign,
                        "intensity": e.intensity,
                        "power_asymmetry": e.power_asymmetry,
                    }
                    for e in s.edges
                ],
            }
            for s in film.scenes
        ],
    }


def _load_cli_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_m3_experiments.py"
    spec = importlib.util.spec_from_file_location("run_m3_experiments", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_torch_narrative_tgn_beats_80_pct_accuracy_and_video_conditioning() -> None:
    from cinema_narrative_gnn.pyg_model import evaluate_torch_model, train_torch_narrative_tgn

    corpus = generate_synthetic_film_corpus(num_films=120, num_scenes=15, seed=42)
    train_films = corpus[:84]
    test_films = corpus[84:]

    model, loss_history = train_torch_narrative_tgn(
        train_films=train_films,
        epochs=20,
        batch_size=12,
        lr=5e-3,
        hidden_dim=32,
        seed=42,
        device="auto",
    )
    assert loss_history[-1] < loss_history[0]

    metrics = evaluate_torch_model(model, test_films)
    assert metrics.genre_accuracy >= 0.80, f"Expected >= 0.80 genre acc, got {metrics.genre_accuracy}"
    assert (
        metrics.edge_sign_accuracy >= 0.80
    ), f"Expected >= 0.80 edge sign acc, got {metrics.edge_sign_accuracy}"

    # Verify drop-in compatibility with compile_video_conditioning_plan
    plan = compile_video_conditioning_plan(test_films[0], model)  # type: ignore[arg-type]
    assert len(plan.frames) == test_films[0].num_scenes
    assert plan.frames[0].entity_tokens
    assert plan.frames[0].spatial_constraints


def test_checkpoint_save_load_exact_roundtrip(tmp_path: Path) -> None:
    from cinema_narrative_gnn.pyg_model import TorchNarrativeTGN, train_torch_narrative_tgn

    corpus = generate_synthetic_film_corpus(num_films=30, num_scenes=10, seed=7)
    model, _ = train_torch_narrative_tgn(
        train_films=corpus[:24],
        epochs=4,
        batch_size=8,
        lr=5e-3,
        hidden_dim=16,
        use_learned_phase=True,
        seed=7,
        device="cpu",
    )

    sample = corpus[24]
    probs_orig, emb_orig = model.predict_genre_probs(sample)
    _, states_orig = model.encode_film(sample)
    phase_orig = model.predict_phase_probs(sample)
    coh_orig = model.score_narrative_coherence(sample)

    ckpt_path = tmp_path / "checkpoints" / "narrative_tgn.pt"
    model.save_checkpoint(ckpt_path, metadata={"tag": "roundtrip_test", "epoch": 4})
    assert ckpt_path.exists()

    restored, meta = TorchNarrativeTGN.load_checkpoint(ckpt_path, device="cpu")
    assert meta == {"tag": "roundtrip_test", "epoch": 4}
    assert restored.config == model.config

    probs_new, emb_new = restored.predict_genre_probs(sample)
    _, states_new = restored.encode_film(sample)
    phase_new = restored.predict_phase_probs(sample)
    coh_new = restored.score_narrative_coherence(sample)

    np.testing.assert_allclose(probs_new, probs_orig, atol=1e-6)
    np.testing.assert_allclose(emb_new, emb_orig, atol=1e-6)
    np.testing.assert_allclose(phase_new, phase_orig, atol=1e-6)
    assert coh_new == pytest.approx(coh_orig, abs=1e-6)
    assert states_orig[0].keys() == states_new[0].keys()
    for cid in states_orig[0]:
        np.testing.assert_allclose(states_new[0][cid], states_orig[0][cid], atol=1e-6)

    # Check learned phase probabilities form valid distributions
    assert phase_new.shape == (sample.num_scenes, 3)
    np.testing.assert_allclose(phase_new.sum(axis=-1), np.ones(sample.num_scenes), atol=1e-5)


def test_ablation_suite_and_counterfactual_edge_flip() -> None:
    from cinema_narrative_gnn.ablations import (
        ABLATION_CONFIGS,
        run_ablation_suite,
        run_counterfactual_edge_flip,
    )

    corpus = generate_synthetic_film_corpus(num_films=72, num_scenes=12, seed=13)
    train_films = corpus[:48]
    test_films = corpus[48:]

    results, models = run_ablation_suite(
        train_films=train_films,
        test_films=test_films,
        variants=list(ABLATION_CONFIGS.keys()),
        epochs=14,
        batch_size=12,
        lr=5e-3,
        hidden_dim=24,
        seed=13,
        device="auto",
    )

    assert set(results.keys()) == set(ABLATION_CONFIGS.keys())
    for variant, res in results.items():
        assert 0.0 <= res.genre_accuracy <= 1.0
        assert 0.0 <= res.edge_sign_accuracy <= 1.0
        assert res.num_parameters > 0
        row = res.to_latex_row()
        assert "\\\\" in row
        assert variant in res.to_dict()["variant"]

    assert results["full_narrative_tgn"].genre_accuracy >= 0.80
    assert (
        results["full_narrative_tgn"].genre_accuracy >= results["static_gnn"].genre_accuracy
    )

    # Counterfactual Act-II edge-flip sensitivity check
    cf_report = run_counterfactual_edge_flip(
        model=models["full_narrative_tgn"],
        films=test_films,
        flip_fraction=1.0,
        seed=13,
    )
    assert cf_report.num_films_evaluated == len(test_films)
    assert cf_report.num_act2_edges_flipped > 0
    assert cf_report.num_act3_edges_evaluated > 0
    assert cf_report.mean_genre_kl > 0.0
    assert cf_report.mean_genre_l1 > 0.0
    assert cf_report.act3_edge_prob_l1 > 0.0


def test_run_m3_experiments_cli_synthetic_and_corpus_dir(tmp_path: Path) -> None:
    cli = _load_cli_module()

    # 1. Synthetic CLI mode
    syn_out = tmp_path / "syn_out"
    summary = cli.main(
        [
            "--synthetic",
            "--num-films",
            "36",
            "--num-scenes",
            "10",
            "--epochs",
            "4",
            "--batch-size",
            "12",
            "--hidden-dim",
            "16",
            "--variants",
            "static_gnn",
            "full_narrative_tgn",
            "--out-dir",
            str(syn_out),
            "--device",
            "cpu",
        ]
    )
    assert (syn_out / "results_m3.json").exists()
    assert (syn_out / "table_m3.tex").exists()
    assert (syn_out / "checkpoints" / "full_narrative_tgn.pt").exists()
    assert len(summary["latex_table_rows"]) == 2
    assert "full_narrative_tgn" in summary["counterfactual_edge_flip"]

    # 2. --corpus-dir JSONL CLI mode
    corpus_dir = tmp_path / "real_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus = generate_synthetic_film_corpus(num_films=24, num_scenes=10, seed=99)
    with (corpus_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for film in corpus[:18]:
            fh.write(json.dumps(_serialize_film_to_dict(film)) + "\n")
    with (corpus_dir / "test.jsonl").open("w", encoding="utf-8") as fh:
        for film in corpus[18:]:
            fh.write(json.dumps(_serialize_film_to_dict(film)) + "\n")

    real_out = tmp_path / "real_out"
    real_summary = cli.main(
        [
            "--corpus-dir",
            str(corpus_dir),
            "--epochs",
            "3",
            "--batch-size",
            "6",
            "--hidden-dim",
            "16",
            "--variants",
            "full_narrative_tgn",
            "--out-dir",
            str(real_out),
            "--device",
            "cpu",
            "--no-save-checkpoints",
        ]
    )
    assert real_summary["num_train"] == 18
    assert real_summary["num_test"] == 6
    assert (real_out / "results_m3.json").exists()
