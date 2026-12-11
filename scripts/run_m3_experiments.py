"""Milestone M3 CLI: PyTorch NarrativeTGN ablations and counterfactual edge-flip benchmark.

Runs on either `--corpus-dir` (real JSONL corpus with train.jsonl/val.jsonl/test.jsonl)
or `--synthetic` (180-film synthetic benchmark), auto-selects CUDA when available,
saves model checkpoints, and writes `results_m3.json` plus LaTeX-ready table rows.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from cinema_narrative_gnn.ablations import (
    ABLATION_CONFIGS,
    run_ablation_suite,
    run_counterfactual_edge_flip,
)
from cinema_narrative_gnn.dataset import generate_synthetic_film_corpus
from cinema_narrative_gnn.pyg_model import resolve_device
from cinema_narrative_gnn.schema import (
    CharacterNode,
    EdgeType,
    FilmGraphSequence,
    Genre,
    RelationshipEdge,
    SceneGraph,
)


def _deserialize_film(record: dict[str, Any]) -> FilmGraphSequence:
    """Deserialize a JSONL dict record into a FilmGraphSequence."""
    scenes: list[SceneGraph] = []
    for s in record.get("scenes", []):
        nodes = [
            CharacterNode(
                character_id=str(n["character_id"]),
                name=str(n.get("name", n["character_id"])),
                archetype=str(n.get("archetype", "ally")),
                billing_rank=int(n.get("billing_rank", 1)),
                valence=float(n.get("valence", 0.0)),
                agency=float(n.get("agency", 0.5)),
                presence=float(n.get("presence", 1.0)),
                imdb_person_id=n.get("imdb_person_id"),
                static_traits=tuple(float(x) for x in n.get("static_traits", (0.0, 0.0, 0.0, 0.0))),
            )
            for n in s.get("nodes", [])
        ]
        edges = [
            RelationshipEdge(
                source_id=str(e["source_id"]),
                target_id=str(e["target_id"]),
                edge_type=EdgeType(str(e["edge_type"]).lower()),
                sign=int(e["sign"]),
                intensity=float(e.get("intensity", 0.5)),
                power_asymmetry=float(e.get("power_asymmetry", 0.0)),
            )
            for e in s.get("edges", [])
        ]
        scenes.append(
            SceneGraph(
                scene_index=int(s["scene_index"]),
                narrative_time=float(s["narrative_time"]),
                act=int(s["act"]),
                nodes=nodes,
                edges=edges,
                scene_tension=float(s.get("scene_tension", 0.5)),
            )
        )

    genre_raw = str(record["genre"]).lower()
    genre = Genre(genre_raw) if genre_raw in {g.value for g in Genre} else Genre.DRAMA

    return FilmGraphSequence(
        imdb_title_id=str(record["imdb_title_id"]),
        title=str(record["title"]),
        genre=genre,
        rating=float(record.get("rating", 7.0)),
        scenes=scenes,
    )


def _load_jsonl_films(path: Path) -> list[FilmGraphSequence]:
    """Load FilmGraphSequence objects from a JSONL file, using llm_extractor when available."""
    try:
        from cinema_narrative_gnn.llm_extractor import load_corpus_jsonl  # type: ignore[import-not-found]

        return list(load_corpus_jsonl(path))
    except ImportError:
        pass

    films: list[FilmGraphSequence] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            films.append(_deserialize_film(json.loads(stripped)))
    return films


def _stratified_split(
    films: list[FilmGraphSequence],
    train_ratio: float = 0.7,
) -> tuple[list[FilmGraphSequence], list[FilmGraphSequence]]:
    by_genre: dict[Genre, list[FilmGraphSequence]] = defaultdict(list)
    for film in films:
        by_genre[film.genre].append(film)

    train: list[FilmGraphSequence] = []
    test: list[FilmGraphSequence] = []
    for genre in Genre:
        group = by_genre.get(genre, [])
        if not group:
            continue
        split_idx = max(1, int(round(len(group) * train_ratio)))
        if split_idx >= len(group) and len(group) > 1:
            split_idx = len(group) - 1
        train.extend(group[:split_idx])
        test.extend(group[split_idx:])

    if not test and len(train) > 1:
        test.append(train.pop())
    return train, test


def load_dataset(
    corpus_dir: Path | None,
    num_films: int,
    num_scenes: int,
    seed: int,
) -> tuple[list[FilmGraphSequence], list[FilmGraphSequence], str]:
    """Load train/test splits from `--corpus-dir` or generate the synthetic benchmark."""
    if corpus_dir is None:
        corpus = generate_synthetic_film_corpus(
            num_films=num_films, num_scenes=num_scenes, seed=seed
        )
        split = int(round(len(corpus) * 0.7))
        return corpus[:split], corpus[split:], f"synthetic({num_films}x{num_scenes})"

    if corpus_dir.is_file():
        films = _load_jsonl_films(corpus_dir)
        train, test = _stratified_split(films)
        return train, test, f"jsonl({corpus_dir.name})"

    train_path = corpus_dir / "train.jsonl"
    test_path = corpus_dir / "test.jsonl"
    val_path = corpus_dir / "val.jsonl"

    if train_path.exists() and test_path.exists():
        train = _load_jsonl_films(train_path)
        test = _load_jsonl_films(test_path)
        return train, test, f"corpus_dir({corpus_dir.name})"
    if train_path.exists() and val_path.exists():
        train = _load_jsonl_films(train_path)
        test = _load_jsonl_films(val_path)
        return train, test, f"corpus_dir({corpus_dir.name}:val)"

    jsonl_files = sorted(corpus_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in corpus directory: {corpus_dir}")
    all_films: list[FilmGraphSequence] = []
    for jf in jsonl_files:
        all_films.extend(_load_jsonl_films(jf))
    train, test = _stratified_split(all_films)
    return train, test, f"corpus_dir({corpus_dir.name})"


def build_latex_table(rows: list[str]) -> str:
    header = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model Variant & Genre Acc. & Edge-Sign Acc. & Critic $\\mathcal{C}(\\mathcal{G})$ \\\\",
        "\\midrule",
    ]
    footer = [
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(header + rows + footer) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run M3 PyTorch NarrativeTGN ablations and counterfactual edge-flip evaluation."
    )
    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on the 180-film synthetic benchmark (default if --corpus-dir is omitted).",
    )
    src_group.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="Directory (or JSONL file) containing real corpus train.jsonl / val.jsonl / test.jsonl.",
    )
    parser.add_argument("--num-films", type=int, default=180, help="Synthetic corpus size.")
    parser.add_argument("--num-scenes", type=int, default=18, help="Scenes per synthetic film.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/m3_experiments"),
        help="Output directory for checkpoints, results_m3.json, and LaTeX table.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs per variant.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-3, help="AdamW learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden memory dimension.")
    parser.add_argument("--dropout", type=float, default=0.0, help="Readout dropout probability.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto' (prefers CUDA), 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(ABLATION_CONFIGS.keys()),
        choices=list(ABLATION_CONFIGS.keys()),
        help="Ablation variants to run.",
    )
    parser.add_argument(
        "--flip-fraction",
        type=float,
        default=1.0,
        help="Fraction of Act-II edges to flip in counterfactual evaluation.",
    )
    parser.add_argument(
        "--no-vectorized",
        action="store_true",
        help="Use the legacy film-by-film loop instead of vectorized mini-batch training.",
    )
    parser.add_argument(
        "--no-save-checkpoints",
        action="store_true",
        help="Disable saving .pt checkpoints for trained variants.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    target_device = resolve_device(args.device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"

    train_films, test_films, dataset_label = load_dataset(
        corpus_dir=args.corpus_dir,
        num_films=args.num_films,
        num_scenes=args.num_scenes,
        seed=args.seed,
    )

    ablation_results, trained_models = run_ablation_suite(
        train_films=train_films,
        test_films=test_films,
        variants=args.variants,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        seed=args.seed,
        device=target_device,
        vectorized=not args.no_vectorized,
    )

    saved_checkpoints: dict[str, str] = {}
    if not args.no_save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for variant, model in trained_models.items():
            ckpt_path = ckpt_dir / f"{variant}.pt"
            model.save_checkpoint(
                ckpt_path,
                metadata={
                    "variant": variant,
                    "dataset": dataset_label,
                    "seed": args.seed,
                    "metrics": ablation_results[variant].to_dict(),
                },
            )
            saved_checkpoints[variant] = str(ckpt_path.as_posix())

    # Counterfactual Act-II edge-flip evaluation across trained models
    counterfactual_reports: dict[str, dict[str, Any]] = {}
    for variant, model in trained_models.items():
        report = run_counterfactual_edge_flip(
            model=model,
            films=test_films,
            flip_fraction=args.flip_fraction,
            seed=args.seed,
        )
        counterfactual_reports[variant] = report.to_dict()

    latex_rows = [ablation_results[v].to_latex_row() for v in args.variants]
    latex_table = build_latex_table(latex_rows)
    (args.out_dir / "table_m3.tex").write_text(latex_table, encoding="utf-8")

    summary: dict[str, Any] = {
        "dataset": dataset_label,
        "device": str(target_device),
        "num_train": len(train_films),
        "num_test": len(test_films),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "seed": args.seed,
            "flip_fraction": args.flip_fraction,
        },
        "ablations": {v: ablation_results[v].to_dict() for v in args.variants},
        "counterfactual_edge_flip": counterfactual_reports,
        "checkpoints": saved_checkpoints,
        "latex_table_rows": latex_rows,
    }

    results_path = args.out_dir / "results_m3.json"
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
