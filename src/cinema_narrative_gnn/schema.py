"""Core data structures for temporal attributed character-relationship graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import networkx as nx


class Genre(str, Enum):
    """Primary narrative genres modeled in the corpus."""

    THRILLER = "thriller"
    DRAMA = "drama"
    HEIST = "heist"
    TRAGEDY = "tragedy"
    COMEDY = "comedy"
    SCIFI = "scifi"


class EdgeType(str, Enum):
    """Typed interpersonal relationship categories between characters."""

    ALLY = "ally"
    RIVAL = "rival"
    MENTOR = "mentor"
    DECEPTION = "deception"
    KINSHIP = "kinship"
    NEUTRAL = "neutral"


EDGE_TYPE_TO_INDEX: dict[EdgeType, int] = {
    edge_type: idx for idx, edge_type in enumerate(EdgeType)
}
GENRE_TO_INDEX: dict[Genre, int] = {genre: idx for idx, genre in enumerate(Genre)}


@dataclass(frozen=True)
class CharacterNode:
    """Character state at a specific narrative scene."""

    character_id: str
    name: str
    archetype: str
    billing_rank: int
    valence: float
    agency: float
    presence: float = 1.0
    imdb_person_id: str | None = None
    static_traits: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class RelationshipEdge:
    """Directed, signed, typed relationship edge between two characters."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    sign: int
    intensity: float
    power_asymmetry: float = 0.0


@dataclass(frozen=True)
class SceneGraph:
    """Single scene-indexed snapshot in a film's temporal graph."""

    scene_index: int
    narrative_time: float
    act: int
    nodes: list[CharacterNode]
    edges: list[RelationshipEdge]
    scene_tension: float


@dataclass
class FilmGraphSequence:
    """Complete temporal character-relationship graph for a single film."""

    imdb_title_id: str
    title: str
    genre: Genre
    rating: float
    scenes: list[SceneGraph] = field(default_factory=list)

    @property
    def num_scenes(self) -> int:
        return len(self.scenes)

    @property
    def character_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for scene in self.scenes:
            for node in scene.nodes:
                seen.setdefault(node.character_id, None)
        return list(seen.keys())


def to_networkx(scene: SceneGraph) -> nx.DiGraph:
    """Convert a SceneGraph snapshot into a NetworkX directed multigraph view."""
    graph = nx.DiGraph(
        scene_index=scene.scene_index,
        narrative_time=scene.narrative_time,
        act=scene.act,
        scene_tension=scene.scene_tension,
    )
    for node in scene.nodes:
        graph.add_node(
            node.character_id,
            name=node.name,
            archetype=node.archetype,
            billing_rank=node.billing_rank,
            valence=node.valence,
            agency=node.agency,
            presence=node.presence,
        )
    for edge in scene.edges:
        graph.add_edge(
            edge.source_id,
            edge.target_id,
            edge_type=edge.edge_type.value,
            sign=edge.sign,
            intensity=edge.intensity,
            power_asymmetry=edge.power_asymmetry,
        )
    return graph
