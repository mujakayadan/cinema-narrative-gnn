"""Synthetic IMDb-aligned temporal character graph corpus generator."""

from __future__ import annotations

import numpy as np

from cinema_narrative_gnn.schema import (
    CharacterNode,
    EdgeType,
    FilmGraphSequence,
    Genre,
    RelationshipEdge,
    SceneGraph,
)

_ARCHETYPES = ("protagonist", "mentor", "ally", "antagonist", "wildcard")


def _act_for_tau(tau: float) -> int:
    if tau < 0.25:
        return 1
    if tau < 0.75:
        return 2
    return 3


def _build_film_by_genre(
    film_idx: int,
    genre: Genre,
    num_scenes: int,
    rng: np.random.Generator,
) -> FilmGraphSequence:
    """Generate a coherent multi-act character graph sequence for a target genre."""
    num_chars = int(rng.integers(5, 8))
    char_ids = [f"c{i}" for i in range(num_chars)]
    static_traits = [
        tuple(float(x) for x in rng.normal(0.0, 0.5, size=4)) for _ in range(num_chars)
    ]

    # Genre-specific structural priors
    base_rating = {
        Genre.THRILLER: 7.6,
        Genre.DRAMA: 7.5,
        Genre.HEIST: 7.4,
        Genre.TRAGEDY: 7.8,
        Genre.COMEDY: 7.0,
        Genre.SCIFI: 7.5,
    }[genre] + float(rng.normal(0.0, 0.4))

    scenes: list[SceneGraph] = []
    betrayal_triggered = False
    betrayer = "c2"

    for t in range(num_scenes):
        tau = t / max(num_scenes - 1, 1)
        act = _act_for_tau(tau)
        nodes: list[CharacterNode] = []
        edges: list[RelationshipEdge] = []

        for idx, cid in enumerate(char_ids):
            arch = _ARCHETYPES[min(idx, len(_ARCHETYPES) - 1)]
            noise = float(rng.normal(0.0, 0.06))

            if genre == Genre.TRAGEDY:
                valence = float(np.clip(0.5 - 1.15 * tau + noise, -1.0, 1.0))
                agency = float(np.clip(0.75 - 0.45 * tau + noise, 0.05, 1.0))
                tension = float(np.clip(0.25 + 0.7 * tau, 0.0, 1.0))
            elif genre == Genre.COMEDY:
                valence = float(np.clip(0.35 - 0.35 * np.sin(np.pi * tau) + 0.4 * tau + noise, -1.0, 1.0))
                agency = float(np.clip(0.55 + 0.25 * tau + noise, 0.1, 1.0))
                tension = float(np.clip(0.2 + 0.55 * np.sin(np.pi * tau), 0.0, 1.0))
            elif genre == Genre.THRILLER:
                valence = float(np.clip(0.2 - 0.65 * np.sin(np.pi * tau) + noise, -1.0, 1.0))
                agency = float(np.clip(0.45 + 0.45 * tau + noise, 0.1, 1.0))
                tension = float(np.clip(0.3 + 0.65 * (tau**0.8), 0.0, 1.0))
            elif genre == Genre.HEIST:
                valence = float(np.clip(0.25 + 0.3 * np.cos(2 * np.pi * tau) + noise, -1.0, 1.0))
                agency = float(np.clip(0.65 + 0.25 * np.sin(np.pi * tau) + noise, 0.1, 1.0))
                tension = float(np.clip(0.35 + 0.6 * np.sin(np.pi * (tau**1.2)), 0.0, 1.0))
            elif genre == Genre.SCIFI:
                valence = float(np.clip(0.1 + 0.3 * (tau - 0.5) + noise, -1.0, 1.0))
                agency = float(np.clip(0.5 + 0.4 * tau + noise, 0.1, 1.0))
                tension = float(np.clip(0.35 + 0.55 * tau, 0.0, 1.0))
            else:  # DRAMA
                valence = float(np.clip(-0.1 + 0.45 * np.sin(1.2 * np.pi * tau) + noise, -1.0, 1.0))
                agency = float(np.clip(0.4 + 0.45 * tau + noise, 0.1, 1.0))
                tension = float(np.clip(0.25 + 0.55 * np.sin(np.pi * tau), 0.0, 1.0))

            # Mentor exit in Act II/III for Drama / Sci-Fi / Tragedy
            presence = 1.0
            if arch == "mentor" and genre in (Genre.DRAMA, Genre.SCIFI, Genre.TRAGEDY) and tau > 0.62:
                presence = 0.0

            nodes.append(
                CharacterNode(
                    character_id=cid,
                    name=f"Char_{film_idx}_{idx}",
                    archetype=arch,
                    billing_rank=idx + 1,
                    valence=valence,
                    agency=agency,
                    presence=presence,
                    imdb_person_id=f"nm{1000000 + film_idx * 10 + idx}",
                    static_traits=static_traits[idx],
                )
            )

        # Construct genre-characteristic evolving edges
        # Mentor -> Protagonist edge
        if nodes[1].presence > 0.5:
            edges.append(
                RelationshipEdge(
                    source_id="c1",
                    target_id="c0",
                    edge_type=EdgeType.MENTOR,
                    sign=1,
                    intensity=float(np.clip(0.8 - 0.3 * tau, 0.2, 1.0)),
                    power_asymmetry=0.6,
                )
            )

        # Protagonist <-> Ally / Betrayer (c0 <-> c2)
        if genre == Genre.THRILLER and tau >= 0.55:
            betrayal_triggered = True
        if betrayal_triggered:
            edges.append(
                RelationshipEdge(
                    source_id="c0",
                    target_id=betrayer,
                    edge_type=EdgeType.DECEPTION if tau < 0.72 else EdgeType.RIVAL,
                    sign=-1,
                    intensity=0.85,
                    power_asymmetry=-0.2,
                )
            )
            edges.append(
                RelationshipEdge(
                    source_id=betrayer,
                    target_id="c3",
                    edge_type=EdgeType.ALLY,
                    sign=1,
                    intensity=0.75,
                    power_asymmetry=0.0,
                )
            )
        else:
            edges.append(
                RelationshipEdge(
                    source_id="c0",
                    target_id=betrayer,
                    edge_type=EdgeType.ALLY,
                    sign=1,
                    intensity=0.7 if genre != Genre.TRAGEDY or tau < 0.65 else 0.25,
                    power_asymmetry=0.0,
                )
            )

        # Protagonist <-> Antagonist (c0 <-> c3)
        if genre == Genre.COMEDY and tau > 0.78:
            edges.append(
                RelationshipEdge(
                    source_id="c0",
                    target_id="c3",
                    edge_type=EdgeType.ALLY,
                    sign=1,
                    intensity=0.65,
                    power_asymmetry=0.0,
                )
            )
        else:
            edges.append(
                RelationshipEdge(
                    source_id="c0",
                    target_id="c3",
                    edge_type=EdgeType.RIVAL,
                    sign=-1,
                    intensity=float(np.clip(0.4 + 0.55 * tau, 0.2, 1.0)),
                    power_asymmetry=-0.3 if act < 3 else 0.2,
                )
            )

        # Ensemble / supporting edges
        for extra_idx in range(4, num_chars):
            target = "c0" if (genre == Genre.HEIST or extra_idx % 2 == 0) else "c3"
            if genre == Genre.TRAGEDY and act == 2 and extra_idx == 4:
                # Act-II isolation: supporting ally drops off
                continue
            sign = 1 if target == "c0" else -1
            etype = EdgeType.ALLY if sign > 0 else EdgeType.RIVAL
            edges.append(
                RelationshipEdge(
                    source_id=char_ids[extra_idx],
                    target_id=target,
                    edge_type=etype,
                    sign=sign,
                    intensity=float(np.clip(0.5 + rng.uniform(-0.15, 0.25), 0.1, 1.0)),
                    power_asymmetry=0.0,
                )
            )

        scenes.append(
            SceneGraph(
                scene_index=t,
                narrative_time=tau,
                act=act,
                nodes=nodes,
                edges=edges,
                scene_tension=tension,
            )
        )

    return FilmGraphSequence(
        imdb_title_id=f"tt{9000000 + film_idx}",
        title=f"Synthetic_{genre.value.title()}_{film_idx:03d}",
        genre=genre,
        rating=float(np.clip(base_rating, 1.0, 10.0)),
        scenes=scenes,
    )


def generate_synthetic_film_corpus(
    num_films: int = 120,
    num_scenes: int = 18,
    seed: int = 42,
) -> list[FilmGraphSequence]:
    """Generate a balanced multi-genre corpus of temporal film character graphs."""
    rng = np.random.default_rng(seed)
    genres = list(Genre)
    corpus: list[FilmGraphSequence] = []
    for i in range(num_films):
        genre = genres[i % len(genres)]
        corpus.append(_build_film_by_genre(i, genre, num_scenes=num_scenes, rng=rng))
    return corpus
