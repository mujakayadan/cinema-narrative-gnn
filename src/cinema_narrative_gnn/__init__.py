"""Temporal attributed character-relationship GNNs for cinema modeling."""

from __future__ import annotations

import importlib
from typing import Any

from cinema_narrative_gnn.conditioning_adapter import (
    benchmark_narrative_critic,
    compile_multishot_video_prompts,
    export_conditioning_plan_json,
    validate_conditioning_plan_dict,
)
from cinema_narrative_gnn.dataset import generate_synthetic_film_corpus
from cinema_narrative_gnn.imdb_loader import (
    ImdbCastMember,
    ImdbEntityIndex,
    ImdbTitleRecord,
    load_imdb_entity_index,
    normalize_imdb_genres,
)
from cinema_narrative_gnn.llm_extractor import (
    LLMExtractorConfig,
    LLMScreenplayExtractor,
    load_corpus_jsonl,
    save_corpus_jsonl,
)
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
from cinema_narrative_gnn.screenplay_parser import (
    load_moviesum_json,
    load_stage_jsonl,
    parse_screenplay_to_film_graph,
)
from cinema_narrative_gnn.video_conditioning import (
    EntityMemoryToken,
    RelationalSpatialConstraint,
    VideoConditioningFrame,
    VideoConditioningPlan,
    compile_video_conditioning_plan,
)

_LAZY_OPTIONAL_EXPORTS: dict[str, tuple[str, str | None]] = {
    "pyg_model": ("cinema_narrative_gnn.pyg_model", None),
    "ablations": ("cinema_narrative_gnn.ablations", None),
    "TORCH_AVAILABLE": ("cinema_narrative_gnn.pyg_model", "TORCH_AVAILABLE"),
    "TorchNarrativeTGN": ("cinema_narrative_gnn.pyg_model", "TorchNarrativeTGN"),
    "TorchNarrativeTGNConfig": ("cinema_narrative_gnn.pyg_model", "TorchNarrativeTGNConfig"),
    "train_torch_narrative_tgn": ("cinema_narrative_gnn.pyg_model", "train_torch_narrative_tgn"),
    "evaluate_torch_model": ("cinema_narrative_gnn.pyg_model", "evaluate_torch_model"),
    "ABLATION_CONFIGS": ("cinema_narrative_gnn.ablations", "ABLATION_CONFIGS"),
    "AblationResult": ("cinema_narrative_gnn.ablations", "AblationResult"),
    "CounterfactualFlipReport": ("cinema_narrative_gnn.ablations", "CounterfactualFlipReport"),
    "build_ablation_model": ("cinema_narrative_gnn.ablations", "build_ablation_model"),
    "run_ablation_suite": ("cinema_narrative_gnn.ablations", "run_ablation_suite"),
    "run_counterfactual_edge_flip": (
        "cinema_narrative_gnn.ablations",
        "run_counterfactual_edge_flip",
    ),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_OPTIONAL_EXPORTS:
        module_name, attr_name = _LAZY_OPTIONAL_EXPORTS[name]
        module = importlib.import_module(module_name)
        return module if attr_name is None else getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ABLATION_CONFIGS",
    "AblationResult",
    "CharacterNode",
    "CounterfactualFlipReport",
    "EdgeType",
    "EntityMemoryToken",
    "FilmGraphSequence",
    "Genre",
    "ImdbCastMember",
    "ImdbEntityIndex",
    "ImdbTitleRecord",
    "LLMExtractorConfig",
    "LLMScreenplayExtractor",
    "NarrativeTGN",
    "RelationalSpatialConstraint",
    "RelationshipEdge",
    "SceneGraph",
    "TORCH_AVAILABLE",
    "TorchNarrativeTGN",
    "TorchNarrativeTGNConfig",
    "VideoConditioningFrame",
    "VideoConditioningPlan",
    "ablations",
    "benchmark_narrative_critic",
    "build_ablation_model",
    "compile_multishot_video_prompts",
    "compile_video_conditioning_plan",
    "compute_film_dna",
    "evaluate_model",
    "evaluate_torch_model",
    "export_conditioning_plan_json",
    "extract_temporal_motifs",
    "find_similar_films",
    "generate_synthetic_film_corpus",
    "load_corpus_jsonl",
    "load_imdb_entity_index",
    "load_moviesum_json",
    "load_stage_jsonl",
    "normalize_imdb_genres",
    "parse_screenplay_to_film_graph",
    "pyg_model",
    "run_ablation_suite",
    "run_counterfactual_edge_flip",
    "save_corpus_jsonl",
    "train_narrative_tgn",
    "train_torch_narrative_tgn",
    "validate_conditioning_plan_dict",
]
