"""CLI to export a schema-validated VideoConditioningPlan and run the Narrative Critic benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cinema_narrative_gnn.conditioning_adapter import (
    DEFAULT_SCHEMA_PATH,
    benchmark_narrative_critic,
    compile_multishot_video_prompts,
    export_conditioning_plan_json,
    validate_conditioning_plan_dict,
)
from cinema_narrative_gnn.dataset import generate_synthetic_film_corpus
from cinema_narrative_gnn.model import train_narrative_tgn
from cinema_narrative_gnn.video_conditioning import compile_video_conditioning_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a v1 JSON-Schema-validated VideoConditioningPlan, compile multi-shot "
            "video prompts, and run the Narrative Critic continuity-rejection benchmark."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/video_conditioning"),
        help="Directory to write sample plan JSON, prompts JSON, and critic_benchmark.json.",
    )
    parser.add_argument(
        "--backend",
        choices=("wan2.1", "ltx-video", "diffusers"),
        default="wan2.1",
        help="Target open-weight video diffusion backend for multi-shot prompt compilation.",
    )
    parser.add_argument(
        "--num-films",
        type=int,
        default=120,
        help="Total number of synthetic films (70%% train / 30%% held-out benchmark).",
    )
    parser.add_argument(
        "--num-scenes",
        type=int,
        default=18,
        help="Number of scenes per synthetic film.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Training epochs for the reference NarrativeTGN model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for corpus generation, training, and perturbation benchmark.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = generate_synthetic_film_corpus(
        num_films=args.num_films,
        num_scenes=args.num_scenes,
        seed=args.seed,
    )
    split_idx = max(int(len(corpus) * 0.7), 1)
    train_films = corpus[:split_idx]
    test_films = corpus[split_idx:]
    if len(test_films) < 2:
        raise ValueError("Held-out split must contain at least 2 films for critic benchmark.")

    model, _ = train_narrative_tgn(
        train_films,
        epochs=args.epochs,
        lr=0.08,
        hidden_dim=24,
        seed=args.seed,
    )

    sample_film = test_films[0]
    plan = compile_video_conditioning_plan(sample_film, model)

    plan_path = export_conditioning_plan_json(
        plan,
        out_dir / "sample_conditioning_plan.v1.json",
        allowed_root=out_dir,
    )
    # Re-read and re-validate exported JSON on disk
    reloaded = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_conditioning_plan_dict(reloaded)

    prompts = compile_multishot_video_prompts(plan, backend=args.backend)
    prompts_path = out_dir / f"sample_multishot_prompts_{args.backend}.json"
    prompts_path.write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")

    benchmark = benchmark_narrative_critic(test_films, model, seed=args.seed)
    benchmark_path = out_dir / "critic_benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema_path": str(DEFAULT_SCHEMA_PATH),
        "plan_path": str(plan_path),
        "prompts_path": str(prompts_path),
        "benchmark_path": str(benchmark_path),
        "sample_title": plan.title,
        "sample_frames": len(plan.frames),
        "backend": args.backend,
        "critic_benchmark": benchmark,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
