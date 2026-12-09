"""Run the NarrativeTGN benchmark, motif analysis, and generate paper figures."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from cinema_narrative_gnn import (
    Genre,
    compile_video_conditioning_plan,
    evaluate_model,
    extract_temporal_motifs,
    find_similar_films,
    generate_synthetic_film_corpus,
    train_narrative_tgn,
)
from cinema_narrative_gnn.motifs import MOTIF_NAMES

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "paper" / "figures"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    corpus = generate_synthetic_film_corpus(num_films=180, num_scenes=18, seed=42)
    train_films = corpus[:126]
    test_films = corpus[126:]

    model, loss_history = train_narrative_tgn(
        train_films, epochs=25, lr=0.08, hidden_dim=24, seed=42
    )
    metrics = evaluate_model(model, test_films)

    # Motif frequency matrix by genre
    genres = list(Genre)
    motif_matrix = np.zeros((len(genres), len(MOTIF_NAMES)), dtype=np.float64)
    for g_idx, genre in enumerate(genres):
        g_films = [f for f in corpus if f.genre == genre]
        for film in g_films:
            counts = extract_temporal_motifs(film)
            for m_idx, m_name in enumerate(MOTIF_NAMES):
                motif_matrix[g_idx, m_idx] += counts[m_name]
        motif_matrix[g_idx] /= max(len(g_films), 1)

    # Favorite movie DNA retrieval check
    query = test_films[0]
    neighbors = find_similar_films(query, train_films, top_k=5)
    same_genre_at_5 = sum(1 for f, _ in neighbors if f.genre == query.genre) / 5.0

    # Compile a sample video conditioning plan
    plan = compile_video_conditioning_plan(query, model)

    summary = {
        "num_train": len(train_films),
        "num_test": len(test_films),
        "initial_loss": round(loss_history[0], 4),
        "final_loss": round(loss_history[-1], 4),
        "genre_accuracy": round(metrics.genre_accuracy, 4),
        "edge_sign_accuracy": round(metrics.edge_sign_accuracy, 4),
        "mean_coherence_score": round(metrics.mean_coherence_score, 4),
        "dna_precision_at_5_sample": round(same_genre_at_5, 4),
        "sample_plan_frames": len(plan.frames),
        "sample_plan_coherence": plan.coherence_score,
    }
    print(json.dumps(summary, indent=2))
    (FIGURES_DIR / "results_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Figure 1: Training loss + Genre-wise Valence & Tension Trajectories
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=240)

    axes[0].plot(range(1, len(loss_history) + 1), loss_history, color="#1f4e79", linewidth=2.2)
    axes[0].set_title("NarrativeTGN Training Convergence", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Multi-Task Cross-Entropy Loss")
    axes[0].grid(alpha=0.25, linestyle="--")

    taus = np.linspace(0.0, 1.0, 18)
    palette = {
        Genre.THRILLER: "#c0392b",
        Genre.TRAGEDY: "#2c3e50",
        Genre.HEIST: "#d35400",
        Genre.COMEDY: "#27ae60",
        Genre.DRAMA: "#8e44ad",
        Genre.SCIFI: "#2980b9",
    }
    for genre in genres:
        g_films = [f for f in corpus if f.genre == genre]
        mean_val = np.mean(
            [[np.mean([n.valence for n in s.nodes]) for s in f.scenes] for f in g_films],
            axis=0,
        )
        axes[1].plot(taus, mean_val, label=genre.value.title(), color=palette[genre], linewidth=2.0)

    axes[1].axvline(0.25, color="gray", linestyle=":", linewidth=1.0)
    axes[1].axvline(0.75, color="gray", linestyle=":", linewidth=1.0)
    axes[1].text(0.10, 0.52, "Act I", fontsize=8, color="gray")
    axes[1].text(0.47, 0.52, "Act II", fontsize=8, color="gray")
    axes[1].text(0.84, 0.52, "Act III", fontsize=8, color="gray")
    axes[1].set_title("Mean Character Valence by Genre", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Normalized Narrative Time ($\\tau$)")
    axes[1].set_ylabel("Mean Node Valence")
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    axes[1].grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_and_genre_curves.png", dpi=240)
    plt.close(fig)

    # Figure 2: Genre x Motif Heatmap
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.2), dpi=240)
    im = ax2.imshow(motif_matrix, cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(range(len(MOTIF_NAMES)))
    ax2.set_xticklabels([m.replace("_", "\n") for m in MOTIF_NAMES], fontsize=8.5)
    ax2.set_yticks(range(len(genres)))
    ax2.set_yticklabels([g.value.title() for g in genres], fontsize=9)
    ax2.set_title("Temporal Narrative Motif Density Across Genres", fontsize=11, fontweight="bold")

    for i in range(len(genres)):
        for j in range(len(MOTIF_NAMES)):
            val = motif_matrix[i, j]
            text_color = "white" if val > np.max(motif_matrix) * 0.55 else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8.5)

    fig2.colorbar(im, ax=ax2, label="Mean Motif Count per Film")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "motif_heatmap.png", dpi=240)
    plt.close(fig2)


if __name__ == "__main__":
    main()
