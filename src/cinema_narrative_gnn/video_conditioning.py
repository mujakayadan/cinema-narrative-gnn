"""Compile temporal character-relationship graphs into long-form video conditioning plans."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from cinema_narrative_gnn.model import NarrativeTGN
from cinema_narrative_gnn.schema import EdgeType, FilmGraphSequence, SceneGraph


@dataclass(frozen=True)
class EntityMemoryToken:
    """Persistent character identity & latent state token for video diffusion."""

    character_id: str
    archetype: str
    valence: float
    agency: float
    latent_state: list[float]


@dataclass(frozen=True)
class RelationalSpatialConstraint:
    """Camera/blocking/gaze constraint derived from an edge in the scene graph."""

    source_id: str
    target_id: str
    relationship: str
    sign: int
    framing_directive: str


@dataclass(frozen=True)
class VideoConditioningFrame:
    """Scene-level conditioning packet for long-horizon video generation."""

    scene_index: int
    narrative_time: float
    act: int
    scene_tension: float
    entity_tokens: list[EntityMemoryToken]
    spatial_constraints: list[RelationalSpatialConstraint]


@dataclass(frozen=True)
class VideoConditioningPlan:
    """Full-film structural conditioning plan and narrative critic score."""

    imdb_title_id: str
    title: str
    genre: str
    coherence_score: float
    frames: list[VideoConditioningFrame]


def _framing_for_edge(edge_type: EdgeType, sign: int, power_asymmetry: float) -> str:
    if edge_type == EdgeType.DECEPTION:
        return "split_focus_asymmetric_over_shoulder"
    if edge_type == EdgeType.MENTOR:
        return "elevated_two_shot_mentor_foreground" if power_asymmetry > 0.2 else "balanced_two_shot"
    if sign < 0:
        return "shot_reverse_shot_high_contrast_opposition"
    return "warm_two_shot_shared_frame"


def compile_video_conditioning_plan(
    film: FilmGraphSequence,
    model: NarrativeTGN,
) -> VideoConditioningPlan:
    """Compile a FilmGraphSequence into scene-by-scene video conditioning directives."""
    _, states = model.encode_film(film)
    coherence = model.score_narrative_coherence(film)

    frames: list[VideoConditioningFrame] = []
    for scene, state_map in zip(film.scenes, states):
        tokens = [
            EntityMemoryToken(
                character_id=node.character_id,
                archetype=node.archetype,
                valence=round(node.valence, 3),
                agency=round(node.agency, 3),
                latent_state=[
                    round(float(x), 4)
                    for x in state_map.get(node.character_id, np.zeros(model.hidden_dim))[:6]
                ],
            )
            for node in scene.nodes
            if node.presence > 0.5
        ]
        constraints = [
            RelationalSpatialConstraint(
                source_id=edge.source_id,
                target_id=edge.target_id,
                relationship=edge.edge_type.value,
                sign=edge.sign,
                framing_directive=_framing_for_edge(
                    edge.edge_type, edge.sign, edge.power_asymmetry
                ),
            )
            for edge in scene.edges
        ]
        frames.append(
            VideoConditioningFrame(
                scene_index=scene.scene_index,
                narrative_time=round(scene.narrative_time, 3),
                act=scene.act,
                scene_tension=round(scene.scene_tension, 3),
                entity_tokens=tokens,
                spatial_constraints=constraints,
            )
        )

    return VideoConditioningPlan(
        imdb_title_id=film.imdb_title_id,
        title=film.title,
        genre=film.genre.value,
        coherence_score=round(coherence, 4),
        frames=frames,
    )
