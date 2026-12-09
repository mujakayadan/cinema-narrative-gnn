"""End-to-end tests for the cinema_narrative_gnn pipeline."""

from __future__ import annotations

from cinema_narrative_gnn import (
    Genre,
    compile_video_conditioning_plan,
    compute_film_dna,
    evaluate_model,
    extract_temporal_motifs,
    find_similar_films,
    generate_synthetic_film_corpus,
    train_narrative_tgn,
)
from cinema_narrative_gnn.schema import to_networkx


def test_corpus_generation_and_networkx_conversion() -> None:
    corpus = generate_synthetic_film_corpus(num_films=24, num_scenes=12, seed=7)
    assert len(corpus) == 24
    first = corpus[0]
    assert first.num_scenes == 12
    nx_graph = to_networkx(first.scenes[0])
    assert nx_graph.number_of_nodes() >= 5
    assert nx_graph.number_of_edges() >= 2


def test_motif_extraction_and_dna_retrieval() -> None:
    corpus = generate_synthetic_film_corpus(num_films=36, num_scenes=18, seed=11)
    thrillers = [f for f in corpus if f.genre == Genre.THRILLER]
    tragedies = [f for f in corpus if f.genre == Genre.TRAGEDY]

    t_motifs = extract_temporal_motifs(thrillers[0])
    assert t_motifs["betrayal_triangle"] >= 1

    tr_motifs = extract_temporal_motifs(tragedies[0])
    assert tr_motifs["mentor_handoff"] >= 1

    dna = compute_film_dna(thrillers[0])
    assert dna.ndim == 1
    neighbors = find_similar_films(thrillers[0], corpus, top_k=3)
    assert len(neighbors) == 3
    assert neighbors[0][0].genre == Genre.THRILLER


def test_narrative_tgn_training_and_video_conditioning() -> None:
    corpus = generate_synthetic_film_corpus(num_films=90, num_scenes=15, seed=42)
    train_films = corpus[:66]
    test_films = corpus[66:]

    model, loss_history = train_narrative_tgn(train_films, epochs=15, lr=0.1, seed=42)
    assert loss_history[-1] < loss_history[0]

    metrics = evaluate_model(model, test_films)
    assert metrics.genre_accuracy >= 0.75
    assert metrics.edge_sign_accuracy >= 0.75

    plan = compile_video_conditioning_plan(test_films[0], model)
    assert len(plan.frames) == test_films[0].num_scenes
    assert plan.frames[0].entity_tokens
    assert plan.frames[0].spatial_constraints
