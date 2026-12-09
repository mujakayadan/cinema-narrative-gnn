"""Temporal narrative motif mining and 'Favorite Movie DNA' similarity retrieval."""

from __future__ import annotations

import numpy as np

from cinema_narrative_gnn.schema import EdgeType, FilmGraphSequence

MOTIF_NAMES: tuple[str, ...] = (
    "betrayal_triangle",
    "mentor_handoff",
    "act2_isolation",
    "ensemble_convergence",
    "reconciliation_arc",
)


def extract_temporal_motifs(film: FilmGraphSequence) -> dict[str, int]:
    """Detect recurring dramatic graph motifs across a film's scene sequence."""
    counts = {name: 0 for name in MOTIF_NAMES}
    if film.num_scenes < 3:
        return counts

    # Track directed edge sign history: (src, dst) -> list[(act, sign, edge_type)]
    edge_history: dict[tuple[str, str], list[tuple[int, int, EdgeType]]] = {}
    # Track character presence & agency across acts
    char_act_stats: dict[str, dict[int, list[tuple[float, float]]]] = {}
    # Track protagonist (c0) positive degree per act
    act_pos_degrees: dict[int, list[int]] = {1: [], 2: [], 3: []}

    for scene in film.scenes:
        pos_deg = 0
        for node in scene.nodes:
            char_act_stats.setdefault(node.character_id, {}).setdefault(scene.act, []).append(
                (node.presence, node.agency)
            )
        for edge in scene.edges:
            edge_history.setdefault((edge.source_id, edge.target_id), []).append(
                (scene.act, edge.sign, edge.edge_type)
            )
            if edge.sign > 0 and (edge.source_id == "c0" or edge.target_id == "c0"):
                pos_deg += 1
        act_pos_degrees[scene.act].append(pos_deg)

    # 1. Betrayal triangle: an edge flips from positive in Act I/II to negative in Act II/III
    for (_u, _v), hist in edge_history.items():
        early_pos = any(act <= 2 and sign > 0 for act, sign, _ in hist)
        late_neg = any(act >= 2 and sign < 0 for act, sign, _ in hist)
        if early_pos and late_neg:
            counts["betrayal_triangle"] += 1

    # 2. Mentor handoff: MENTOR edge exists early, then mentor exits (presence -> 0) later
    for (src, _dst), hist in edge_history.items():
        if any(etype == EdgeType.MENTOR and act <= 2 for act, _, etype in hist):
            act3_stats = char_act_stats.get(src, {}).get(3, [])
            if act3_stats and np.mean([p for p, _ in act3_stats]) < 0.25:
                counts["mentor_handoff"] += 1

    # 3. Act-II isolation: protagonist positive degree drops noticeably in Act II
    if act_pos_degrees[1] and act_pos_degrees[2]:
        d1 = float(np.mean(act_pos_degrees[1]))
        d2 = float(np.mean(act_pos_degrees[2]))
        if d1 > 0 and d2 <= 0.75 * d1:
            counts["act2_isolation"] = 1

    # 4. Ensemble convergence: >= 3 positive edges incident to protagonist in Act II/III
    act23_pos = [
        len([e for e in s.edges if e.sign > 0 and (e.source_id == "c0" or e.target_id == "c0")])
        for s in film.scenes
        if s.act >= 2
    ]
    if act23_pos and max(act23_pos) >= 3:
        counts["ensemble_convergence"] = 1

    # 5. Reconciliation arc: edge transitions from negative in Act I/II to positive in Act III
    for (_u, _v), hist in edge_history.items():
        early_neg = any(act <= 2 and sign < 0 for act, sign, _ in hist)
        late_pos = any(act == 3 and sign > 0 for act, sign, _ in hist)
        if early_neg and late_pos:
            counts["reconciliation_arc"] += 1

    return counts


def compute_film_dna(film: FilmGraphSequence) -> np.ndarray:
    """Compute a normalized 'Narrative DNA' embedding combining motifs and arc curves."""
    motifs = extract_temporal_motifs(film)
    motif_vec = np.array([float(motifs[k]) for k in MOTIF_NAMES], dtype=np.float64)

    act_valences = []
    act_tensions = []
    act_pos_ratios = []
    for act in (1, 2, 3):
        scenes = [s for s in film.scenes if s.act == act]
        if not scenes:
            act_valences.append(0.0)
            act_tensions.append(0.0)
            act_pos_ratios.append(0.5)
            continue
        vals = [n.valence for s in scenes for n in s.nodes]
        tens = [s.scene_tension for s in scenes]
        signs = [1.0 if e.sign > 0 else 0.0 for s in scenes for e in s.edges]
        act_valences.append(float(np.mean(vals)) if vals else 0.0)
        act_tensions.append(float(np.mean(tens)) if tens else 0.0)
        act_pos_ratios.append(float(np.mean(signs)) if signs else 0.5)

    dna = np.concatenate(
        [
            motif_vec,
            np.array(act_valences, dtype=np.float64),
            np.array(act_tensions, dtype=np.float64),
            np.array(act_pos_ratios, dtype=np.float64),
        ]
    )
    norm = float(np.linalg.norm(dna))
    return dna / norm if norm > 1e-8 else dna


def find_similar_films(
    query_film: FilmGraphSequence,
    corpus: list[FilmGraphSequence],
    top_k: int = 5,
) -> list[tuple[FilmGraphSequence, float]]:
    """Retrieve the top-k films with the closest Narrative DNA via cosine similarity."""
    q_dna = compute_film_dna(query_film)
    scored: list[tuple[FilmGraphSequence, float]] = []
    for candidate in corpus:
        if candidate.imdb_title_id == query_film.imdb_title_id:
            continue
        c_dna = compute_film_dna(candidate)
        sim = float(np.dot(q_dna, c_dna))
        scored.append((candidate, sim))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]
