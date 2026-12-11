"""Ablation study baselines and counterfactual Act-II edge-flip evaluation for NarrativeTGN."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np

from cinema_narrative_gnn.pyg_model import (
    TorchNarrativeTGN,
    evaluate_torch_model,
    resolve_device,
    train_torch_narrative_tgn,
)
from cinema_narrative_gnn.schema import (
    EdgeType,
    FilmGraphSequence,
    RelationshipEdge,
    SceneGraph,
)

ABLATION_CONFIGS: dict[str, dict[str, bool]] = {
    "static_gnn": {
        "use_temporal": False,
        "use_signed_channels": True,
        "use_act_phase": False,
        "use_learned_phase": False,
    },
    "unsigned_tgn": {
        "use_temporal": True,
        "use_signed_channels": False,
        "use_act_phase": True,
        "use_learned_phase": False,
    },
    "no_act_phase_tgn": {
        "use_temporal": True,
        "use_signed_channels": True,
        "use_act_phase": False,
        "use_learned_phase": False,
    },
    "full_narrative_tgn": {
        "use_temporal": True,
        "use_signed_channels": True,
        "use_act_phase": True,
        "use_learned_phase": False,
    },
    "full_narrative_tgn_learned_phase": {
        "use_temporal": True,
        "use_signed_channels": True,
        "use_act_phase": True,
        "use_learned_phase": True,
    },
}

ABLATION_DISPLAY_NAMES: dict[str, str] = {
    "static_gnn": "Static GNN (no temporal memory)",
    "unsigned_tgn": "Unsigned TGN (single message channel)",
    "no_act_phase_tgn": "No Act-Phase TGN (w/o $\\phi(\\tau)$)",
    "full_narrative_tgn": "Full NarrativeTGN (PyTorch)",
    "full_narrative_tgn_learned_phase": "Full NarrativeTGN + Learned Phase Head",
}


@dataclass(frozen=True)
class AblationResult:
    """Quantitative benchmark result for a single NarrativeTGN ablation variant."""

    variant: str
    genre_accuracy: float
    edge_sign_accuracy: float
    mean_coherence_score: float
    initial_loss: float
    final_loss: float
    train_seconds: float
    num_parameters: int
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "genre_accuracy": round(self.genre_accuracy, 4),
            "edge_sign_accuracy": round(self.edge_sign_accuracy, 4),
            "mean_coherence_score": round(self.mean_coherence_score, 4),
            "initial_loss": round(self.initial_loss, 4),
            "final_loss": round(self.final_loss, 4),
            "train_seconds": round(self.train_seconds, 3),
            "num_parameters": self.num_parameters,
            "config": self.config,
        }

    def to_latex_row(self) -> str:
        label = ABLATION_DISPLAY_NAMES.get(self.variant, self.variant.replace("_", "\\_"))
        return (
            f"{label} & {self.genre_accuracy * 100:.1f}\\% & "
            f"{self.edge_sign_accuracy * 100:.1f}\\% & "
            f"{self.mean_coherence_score:.3f} \\\\"
        )


@dataclass(frozen=True)
class CounterfactualFlipReport:
    """Sensitivity of genre predictions and Act-III dynamics to Act-II edge-sign flips."""

    num_films_evaluated: int
    num_act2_edges_flipped: int
    num_act3_edges_evaluated: int
    mean_genre_kl: float
    mean_genre_l1: float
    genre_pred_flip_rate: float
    act3_edge_sign_flip_rate: float
    act3_edge_prob_l1: float
    mean_coherence_orig: float
    mean_coherence_cf: float
    mean_coherence_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_films_evaluated": self.num_films_evaluated,
            "num_act2_edges_flipped": self.num_act2_edges_flipped,
            "num_act3_edges_evaluated": self.num_act3_edges_evaluated,
            "mean_genre_kl": round(self.mean_genre_kl, 6),
            "mean_genre_l1": round(self.mean_genre_l1, 6),
            "genre_pred_flip_rate": round(self.genre_pred_flip_rate, 4),
            "act3_edge_sign_flip_rate": round(self.act3_edge_sign_flip_rate, 4),
            "act3_edge_prob_l1": round(self.act3_edge_prob_l1, 6),
            "mean_coherence_orig": round(self.mean_coherence_orig, 4),
            "mean_coherence_cf": round(self.mean_coherence_cf, 4),
            "mean_coherence_delta": round(self.mean_coherence_delta, 4),
        }


def build_ablation_model(
    variant: str,
    hidden_dim: int = 32,
    dropout: float = 0.0,
    seed: int = 42,
    device: str | Any = "auto",
) -> TorchNarrativeTGN:
    """Instantiate a TorchNarrativeTGN configured for a named ablation variant."""
    if variant not in ABLATION_CONFIGS:
        valid = ", ".join(ABLATION_CONFIGS.keys())
        raise ValueError(f"Unknown ablation variant '{variant}'. Expected one of: {valid}")
    flags = ABLATION_CONFIGS[variant]
    model = TorchNarrativeTGN(
        hidden_dim=hidden_dim,
        dropout=dropout,
        seed=seed,
        **flags,
    )
    model.to(resolve_device(device))
    return model


def run_ablation_suite(
    train_films: list[FilmGraphSequence],
    test_films: list[FilmGraphSequence],
    variants: Sequence[str] | None = None,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 3e-3,
    hidden_dim: int = 32,
    dropout: float = 0.0,
    seed: int = 42,
    device: str | Any = "auto",
    vectorized: bool = True,
) -> tuple[dict[str, AblationResult], dict[str, TorchNarrativeTGN]]:
    """Train and evaluate all requested ablation variants on the same train/test split."""
    selected = list(variants) if variants is not None else list(ABLATION_CONFIGS.keys())
    results: dict[str, AblationResult] = {}
    models: dict[str, TorchNarrativeTGN] = {}

    for variant in selected:
        model = build_ablation_model(
            variant=variant,
            hidden_dim=hidden_dim,
            dropout=dropout,
            seed=seed,
            device=device,
        )
        t0 = time.perf_counter()
        model, loss_history = train_torch_narrative_tgn(
            train_films=train_films,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            hidden_dim=hidden_dim,
            dropout=dropout,
            seed=seed,
            device=device,
            model=model,
            vectorized=vectorized,
        )
        elapsed = time.perf_counter() - t0
        metrics = evaluate_torch_model(model, test_films)
        num_params = sum(p.numel() for p in model.parameters())

        results[variant] = AblationResult(
            variant=variant,
            genre_accuracy=metrics.genre_accuracy,
            edge_sign_accuracy=metrics.edge_sign_accuracy,
            mean_coherence_score=metrics.mean_coherence_score,
            initial_loss=loss_history[0] if loss_history else 0.0,
            final_loss=loss_history[-1] if loss_history else 0.0,
            train_seconds=elapsed,
            num_parameters=num_params,
            config=model.config.to_dict(),
        )
        models[variant] = model

    return results, models


def _flipped_edge_type(edge_type: EdgeType, new_sign: int) -> EdgeType:
    if new_sign < 0:
        if edge_type in (EdgeType.ALLY, EdgeType.MENTOR, EdgeType.KINSHIP):
            return EdgeType.RIVAL
        return edge_type
    if edge_type in (EdgeType.RIVAL, EdgeType.DECEPTION):
        return EdgeType.ALLY
    return edge_type


def flip_act2_edges(
    film: FilmGraphSequence,
    flip_fraction: float = 1.0,
    flip_edge_type: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[FilmGraphSequence, int]:
    """Return a counterfactual copy of `film` with key Act-II edge signs flipped.

    Act-I and Act-III scenes remain untouched so downstream shifts isolate causal
    propagation through character memory.
    """
    frac = float(np.clip(flip_fraction, 0.0, 1.0))
    new_scenes: list[SceneGraph] = []
    flipped_count = 0

    for scene in film.scenes:
        if scene.act != 2 or not scene.edges or frac <= 0.0:
            new_scenes.append(scene)
            continue

        # Select top-intensity Act-II edges (or all when flip_fraction == 1.0)
        n_edges = len(scene.edges)
        n_flip = max(1, int(round(n_edges * frac)))
        if n_flip >= n_edges:
            flip_indices = set(range(n_edges))
        else:
            # Prioritize high-intensity key edges, breaking ties randomly when rng is given
            order = sorted(
                range(n_edges),
                key=lambda i: (
                    scene.edges[i].intensity,
                    float(rng.random()) if rng is not None else -i,
                ),
                reverse=True,
            )
            flip_indices = set(order[:n_flip])

        new_edges: list[RelationshipEdge] = []
        for idx, edge in enumerate(scene.edges):
            if idx in flip_indices:
                new_sign = -1 if edge.sign >= 0 else 1
                new_etype = (
                    _flipped_edge_type(edge.edge_type, new_sign)
                    if flip_edge_type
                    else edge.edge_type
                )
                new_edges.append(
                    RelationshipEdge(
                        source_id=edge.source_id,
                        target_id=edge.target_id,
                        edge_type=new_etype,
                        sign=new_sign,
                        intensity=edge.intensity,
                        power_asymmetry=-edge.power_asymmetry,
                    )
                )
                flipped_count += 1
            else:
                new_edges.append(edge)

        new_scenes.append(
            SceneGraph(
                scene_index=scene.scene_index,
                narrative_time=scene.narrative_time,
                act=scene.act,
                nodes=list(scene.nodes),
                edges=new_edges,
                scene_tension=scene.scene_tension,
            )
        )

    cf_film = FilmGraphSequence(
        imdb_title_id=film.imdb_title_id,
        title=f"{film.title}__cf_act2_flip",
        genre=film.genre,
        rating=film.rating,
        scenes=new_scenes,
    )
    return cf_film, flipped_count


def run_counterfactual_edge_flip(
    model: Any,
    films: Sequence[FilmGraphSequence],
    flip_fraction: float = 1.0,
    flip_edge_type: bool = True,
    seed: int = 42,
) -> CounterfactualFlipReport:
    """Evaluate genre-probability shift (KL/L1) and Act-III edge-sign flip rate.

    Flips key Act-II cooperative/adversarial edges and measures how character-memory
    propagation alters (a) film-level genre probabilities and (b) Act-III next-scene
    edge-sign predictions and Narrative Critic coherence.
    """
    rng = np.random.default_rng(seed)
    eps = 1e-7

    genre_kls: list[float] = []
    genre_l1s: list[float] = []
    genre_flips = 0

    act3_edge_flips = 0
    act3_edge_total = 0
    act3_prob_l1s: list[float] = []

    coh_orig_list: list[float] = []
    coh_cf_list: list[float] = []
    total_act2_flipped = 0

    for film in films:
        cf_film, n_flipped = flip_act2_edges(
            film,
            flip_fraction=flip_fraction,
            flip_edge_type=flip_edge_type,
            rng=rng,
        )
        total_act2_flipped += n_flipped

        p_orig, _ = model.predict_genre_probs(film)
        p_cf, _ = model.predict_genre_probs(cf_film)

        p_o = np.clip(np.asarray(p_orig, dtype=np.float64), eps, 1.0)
        p_c = np.clip(np.asarray(p_cf, dtype=np.float64), eps, 1.0)
        p_o = p_o / np.sum(p_o)
        p_c = p_c / np.sum(p_c)

        kl = float(np.sum(p_o * np.log(p_o / p_c)))
        l1 = float(np.sum(np.abs(p_o - p_c)))
        genre_kls.append(max(kl, 0.0))
        genre_l1s.append(l1)
        if int(np.argmax(p_o)) != int(np.argmax(p_c)):
            genre_flips += 1

        # Compare Act-III next-scene edge-sign predictions under original vs. counterfactual memory
        _, states_orig = model.encode_film(film)
        _, states_cf = model.encode_film(cf_film)

        for idx in range(len(film.scenes) - 1):
            next_scene = film.scenes[idx + 1]
            if next_scene.act != 3:
                continue
            curr_o = states_orig[idx]
            curr_c = states_cf[idx]
            for edge in next_scene.edges:
                if (
                    edge.source_id in curr_o
                    and edge.target_id in curr_o
                    and edge.source_id in curr_c
                    and edge.target_id in curr_c
                ):
                    ep_o = model.predict_edge_sign_prob(
                        curr_o[edge.source_id],
                        curr_o[edge.target_id],
                        next_scene.narrative_time,
                    )
                    ep_c = model.predict_edge_sign_prob(
                        curr_c[edge.source_id],
                        curr_c[edge.target_id],
                        next_scene.narrative_time,
                    )
                    act3_prob_l1s.append(float(np.sum(np.abs(ep_o - ep_c))))
                    if int(np.argmax(ep_o)) != int(np.argmax(ep_c)):
                        act3_edge_flips += 1
                    act3_edge_total += 1

        coh_orig_list.append(float(model.score_narrative_coherence(film)))
        coh_cf_list.append(float(model.score_narrative_coherence(cf_film)))

    mean_coh_o = float(np.mean(coh_orig_list)) if coh_orig_list else 0.0
    mean_coh_c = float(np.mean(coh_cf_list)) if coh_cf_list else 0.0

    return CounterfactualFlipReport(
        num_films_evaluated=len(films),
        num_act2_edges_flipped=total_act2_flipped,
        num_act3_edges_evaluated=act3_edge_total,
        mean_genre_kl=float(np.mean(genre_kls)) if genre_kls else 0.0,
        mean_genre_l1=float(np.mean(genre_l1s)) if genre_l1s else 0.0,
        genre_pred_flip_rate=genre_flips / max(len(films), 1),
        act3_edge_sign_flip_rate=act3_edge_flips / max(act3_edge_total, 1),
        act3_edge_prob_l1=float(np.mean(act3_prob_l1s)) if act3_prob_l1s else 0.0,
        mean_coherence_orig=mean_coh_o,
        mean_coherence_cf=mean_coh_c,
        mean_coherence_delta=mean_coh_o - mean_coh_c,
    )
