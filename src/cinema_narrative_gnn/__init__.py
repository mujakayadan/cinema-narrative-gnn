"""Temporal attributed character-relationship GNNs for cinema modeling."""

from cinema_narrative_gnn.dataset import generate_synthetic_film_corpus
from cinema_narrative_gnn.model import NarrativeTGN, evaluate_model, train_narrative_tgn
from cinema_narrative_gnn.motifs import compute_film_dna, extract_temporal_motifs, find_similar_films
from cinema_narrative_gnn.schema import (
    CharacterNode,
    EdgeType,
    FilmGraphSequence,
    Genre,
    RelationshipEdge,
    SceneGraph,
)
from cinema_narrative_gnn.video_conditioning import compile_video_conditioning_plan

__all__ = [
    "CharacterNode",
    "EdgeType",
    "FilmGraphSequence",
    "Genre",
    "NarrativeTGN",
    "RelationshipEdge",
    "SceneGraph",
    "compile_video_conditioning_plan",
    "compute_film_dna",
    "evaluate_model",
    "extract_temporal_motifs",
    "find_similar_films",
    "generate_synthetic_film_corpus",
    "train_narrative_tgn",
]
