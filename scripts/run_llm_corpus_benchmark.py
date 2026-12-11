#!/usr/bin/env python
"""LLM-extracted vs heuristic-extracted corpus benchmark for NarrativeTGN.

Runs LLMScreenplayExtractor (scene-window batching + concurrent workers + JSONL
checkpoint/resume) over real IMDb+MovieSum films, then trains the same NarrativeTGN
variants on the LLM corpus and on the heuristic corpus built from the *exact same films*
and the *exact same film-id split*.

Example:
    uv run python scripts/run_llm_corpus_benchmark.py --data-dir data/real \
        --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-14B-Instruct \
        --limit 100 --max-workers 8 --resume
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any

from cinema_narrative_gnn.ablations import run_ablation_suite
from cinema_narrative_gnn.imdb_loader import ImdbEntityIndex, load_imdb_entity_index
from cinema_narrative_gnn.llm_extractor import LLMScreenplayExtractor, save_corpus_jsonl
from cinema_narrative_gnn.pyg_model import resolve_device
from cinema_narrative_gnn.schema import FilmGraphSequence
from cinema_narrative_gnn.screenplay_parser import parse_screenplay_to_film_graph

logger = logging.getLogger("run_llm_corpus_benchmark")
_SCRIPTS = Path(__file__).resolve().parent


def _load_prepare_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "prepare_real_corpus", _SCRIPTS / "prepare_real_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("prepare_real_corpus", module)
    spec.loader.exec_module(module)
    return module


def split_ids(
    films: list[FilmGraphSequence], train_ratio: float, seed: int
) -> tuple[set[str], set[str]]:
    """Deterministic genre-stratified train/test split over film ids."""
    by_genre: dict[str, list[str]] = defaultdict(list)
    for film in films:
        by_genre[film.genre.value].append(film.imdb_title_id)
    rng = random.Random(seed)
    train: set[str] = set()
    test: set[str] = set()
    for genre in sorted(by_genre):
        ids = sorted(by_genre[genre])
        rng.shuffle(ids)
        cut = int(round(len(ids) * train_ratio))
        if len(ids) > 1:
            cut = min(max(cut, 1), len(ids) - 1)
        train.update(ids[:cut])
        test.update(ids[cut:])
    if not test and len(train) > 1:
        test.add(sorted(train).pop())
        train -= test
    return train, test


def collect_records(prep: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    data_dir: Path = args.data_dir.resolve()
    files: list[Path] = []
    files.extend(prep._discover_screenplay_files(data_dir, args.moviesum_path, "moviesum"))
    records: list[dict[str, Any]] = []
    for path in files:
        root = data_dir if str(path.resolve()).startswith(str(data_dir)) else path.parent
        for rec in prep.iter_screenplay_records(path, allowed_root=root):
            records.append(prep._normalize_screenplay_record(rec))
            if len(records) >= args.limit * 3:  # over-read; short films are filtered below
                return records
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/real"))
    ap.add_argument("--moviesum-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    ap.add_argument("--checkpoint", type=Path, default=Path("data/real/llm_extraction.ckpt.jsonl"))
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--api-key", default="EMPTY", help="Bearer key for the LLM server (never logged)")
    ap.add_argument("--limit", type=int, default=100, help="Number of films (min-scenes filtered)")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--scenes-per-window", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--min-scenes", type=int, default=2)
    ap.add_argument("--max-scenes", type=int, default=60, help="Truncate long films to bound cost")
    ap.add_argument("--min-votes", type=int, default=100)
    ap.add_argument("--resume", action="store_true", help="Reuse films already in --checkpoint")
    ap.add_argument("--require-llm", action="store_true", default=True)
    ap.add_argument("--variants", nargs="+", default=["static_gnn", "full_narrative_tgn"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    extractor = LLMScreenplayExtractor(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
        fallback_to_heuristics=True,
        scenes_per_window=args.scenes_per_window,
        max_workers=args.max_workers,
    )
    if not extractor.is_available(timeout_seconds=5.0):
        print(
            f"ERROR: no OpenAI-compatible LLM server reachable at {args.base_url}. "
            "Start Ollama (`ollama serve`, base-url http://localhost:11434/v1) or vLLM "
            "(`vllm serve <model>`), then re-run.",
            file=sys.stderr,
        )
        return 2

    prep = _load_prepare_module()
    data_dir = args.data_dir.resolve()
    imdb_index: ImdbEntityIndex | None = None
    basics = prep._find_imdb_file(data_dir, "title.basics.tsv.gz")
    if basics is not None:
        imdb_index = load_imdb_entity_index(
            basics,
            principals_path=prep._find_imdb_file(data_dir, "title.principals.tsv.gz"),
            ratings_path=prep._find_imdb_file(data_dir, "title.ratings.tsv.gz"),
            min_votes=args.min_votes,
            allowed_root=data_dir,
        )

    # 1. Select films (heuristic parse defines the shared film set).
    records = collect_records(prep, args)
    selected: list[dict[str, Any]] = []
    heuristic: dict[str, FilmGraphSequence] = {}
    for rec in records:
        film = parse_screenplay_to_film_graph(rec, imdb_index=imdb_index)
        if film.num_scenes < args.min_scenes or film.imdb_title_id in heuristic:
            continue
        if film.num_scenes > args.max_scenes and isinstance(rec.get("scenes"), list):
            rec = {**rec, "scenes": rec["scenes"][: args.max_scenes]}
            film = parse_screenplay_to_film_graph(rec, imdb_index=imdb_index)
        rec = {**rec, "imdb_title_id": film.imdb_title_id}
        heuristic[film.imdb_title_id] = film
        selected.append(rec)
        if len(selected) >= args.limit:
            break
    if not selected:
        print("ERROR: no screenplay records found; check --data-dir/--moviesum-path", file=sys.stderr)
        return 3
    logger.info("Selected %d films", len(selected))

    # 2. Concurrent LLM extraction with checkpoint/resume.
    t0 = time.time()
    llm_films_list = extractor.extract_corpus(
        selected,
        imdb_index=imdb_index,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
        max_workers=args.max_workers,
    )
    extract_seconds = time.time() - t0
    llm_films = {f.imdb_title_id: f for f in llm_films_list}
    shared_ids = sorted(set(llm_films) & set(heuristic))

    # 3. Identical split for both corpora.
    train_ids, test_ids = split_ids([heuristic[i] for i in shared_ids], args.train_ratio, args.seed)
    device = resolve_device(args.device)
    results: dict[str, Any] = {}
    for name, corpus in (("llm", llm_films), ("heuristic", heuristic)):
        train = [corpus[i] for i in shared_ids if i in train_ids]
        test = [corpus[i] for i in shared_ids if i in test_ids]
        ablations, _ = run_ablation_suite(
            train_films=train,
            test_films=test,
            variants=args.variants,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            seed=args.seed,
            device=device,
        )
        results[name] = {
            "num_train": len(train),
            "num_test": len(test),
            "num_edges": sum(len(s.edges) for f in corpus.values() for s in f.scenes),
            "num_nodes": sum(len(s.nodes) for f in corpus.values() for s in f.scenes),
            "ablations": {v: ablations[v].to_dict() for v in args.variants},
        }

    stats = dict(extractor.stats)
    total = max(1, stats["scenes_total"])
    manifest = {
        "num_films": len(shared_ids),
        "num_scenes": sum(llm_films[i].num_scenes for i in shared_ids),
        "film_ids": shared_ids,
        "train_ids": sorted(train_ids),
        "test_ids": sorted(test_ids),
        "model": args.model,
        "base_url_host": args.base_url.split("//")[-1].split("/")[0],
        "scenes_per_window": args.scenes_per_window,
        "max_workers": args.max_workers,
        "extraction_seconds": round(extract_seconds, 1),
        "extractor_stats": {k: v for k, v in stats.items() if k != "last_error"},
        "llm_scene_success_rate": round(stats["scenes_llm_ok"] / total, 4),
        "seed": args.seed,
        "source": "MovieSum" + (" + IMDb" if imdb_index is not None else ""),
    }
    summary = {
        "dataset": f"llm_vs_heuristic({len(shared_ids)} films)",
        "device": str(device),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
            "seed": args.seed,
        },
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results_m3_llm.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "llm_corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    save_corpus_jsonl(llm_films_list, args.checkpoint.with_suffix(".corpus.jsonl"))
    print(json.dumps({"manifest": manifest, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
