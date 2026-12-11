"""JSONL corpus serialization and OpenAI-compatible LLM screenplay relation extractor (M2)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np

from cinema_narrative_gnn.imdb_loader import (
    ImdbEntityIndex,
    normalize_name,
    validate_input_path,
)
from cinema_narrative_gnn.schema import (
    CharacterNode,
    EdgeType,
    FilmGraphSequence,
    Genre,
    RelationshipEdge,
    SceneGraph,
)
from cinema_narrative_gnn.screenplay_parser import (
    ParsedScene,
    _ARCHETYPES_BY_RANK,
    _deterministic_traits,
    _parse_raw_script_text,
    _parse_structured_scenes,
    parse_screenplay_to_film_graph,
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_VALID_EDGE_TYPES: dict[str, EdgeType] = {edge_type.value: edge_type for edge_type in EdgeType}

_SYSTEM_PROMPT = (
    "You are a screenplay narrative graph extractor. "
    "Given a single screenplay scene, identify canonical characters, merge coreference aliases "
    "(e.g., nicknames, titles, full names referring to the same person), estimate per-character "
    "emotional valence in [-1.0, 1.0] and narrative agency in [0.0, 1.0], and extract directed "
    "interpersonal relationship edges.\n"
    "Respond ONLY with a valid JSON object matching this exact schema:\n"
    "{\n"
    '  "aliases": {"ALIAS_NAME": "CANONICAL_NAME"},\n'
    '  "scene_tension": 0.5,\n'
    '  "characters": [\n'
    '    {"name": "CANONICAL_NAME", "aliases": ["ALIAS_NAME"], "valence": 0.0, "agency": 0.5, "presence": 1.0}\n'
    "  ],\n"
    '  "relationships": [\n'
    '    {"source": "CANONICAL_A", "target": "CANONICAL_B", '
    '"edge_type": "ally|rival|mentor|deception|kinship|neutral", '
    '"sign": 1, "intensity": 0.5, "power_asymmetry": 0.0}\n'
    "  ]\n"
    "}\n"
    "Rules: sign must be 1 or -1; edge_type must be one of ally, rival, mentor, deception, kinship, neutral; "
    "valence and power_asymmetry must be in [-1.0, 1.0]; agency, presence, intensity, and scene_tension "
    "must be in [0.0, 1.0]. Do not include any commentary outside the JSON object."
)


_WINDOW_SYSTEM_PROMPT = (
    _SYSTEM_PROMPT.split("Respond ONLY")[0]
    + "You will receive several scenes delimited by '=== SCENE <n> ==='. "
    "Respond ONLY with a valid JSON object {\"scenes\": [ ... ]} containing exactly one entry per "
    "input scene, in order. Each entry has the keys: scene_index (the integer n), aliases, "
    "scene_tension, characters, relationships, using this per-scene schema:\n"
    + _SYSTEM_PROMPT.split("exact schema:\n")[1]
)


class LLMExtractionError(RuntimeError):
    """Raised when an LLM response cannot be retrieved or violates the extraction schema."""


# ---------------------------------------------------------------------------
# JSONL serialization for FilmGraphSequence
# ---------------------------------------------------------------------------


def _character_to_dict(node: CharacterNode) -> dict[str, Any]:
    return {
        "character_id": node.character_id,
        "name": node.name,
        "archetype": node.archetype,
        "billing_rank": int(node.billing_rank),
        "valence": float(node.valence),
        "agency": float(node.agency),
        "presence": float(node.presence),
        "imdb_person_id": node.imdb_person_id,
        "static_traits": [float(x) for x in node.static_traits],
    }


def _character_from_dict(data: dict[str, Any]) -> CharacterNode:
    raw_traits = data.get("static_traits", (0.0, 0.0, 0.0, 0.0))
    return CharacterNode(
        character_id=str(data["character_id"]),
        name=str(data["name"]),
        archetype=str(data["archetype"]),
        billing_rank=int(data["billing_rank"]),
        valence=float(data["valence"]),
        agency=float(data["agency"]),
        presence=float(data.get("presence", 1.0)),
        imdb_person_id=(
            str(data["imdb_person_id"]) if data.get("imdb_person_id") is not None else None
        ),
        static_traits=tuple(float(x) for x in raw_traits),
    )


def _edge_to_dict(edge: RelationshipEdge) -> dict[str, Any]:
    return {
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "edge_type": edge.edge_type.value,
        "sign": int(edge.sign),
        "intensity": float(edge.intensity),
        "power_asymmetry": float(edge.power_asymmetry),
    }


def _edge_from_dict(data: dict[str, Any]) -> RelationshipEdge:
    return RelationshipEdge(
        source_id=str(data["source_id"]),
        target_id=str(data["target_id"]),
        edge_type=EdgeType(str(data["edge_type"])),
        sign=int(data["sign"]),
        intensity=float(data["intensity"]),
        power_asymmetry=float(data.get("power_asymmetry", 0.0)),
    )


def _scene_to_dict(scene: SceneGraph) -> dict[str, Any]:
    return {
        "scene_index": int(scene.scene_index),
        "narrative_time": float(scene.narrative_time),
        "act": int(scene.act),
        "nodes": [_character_to_dict(node) for node in scene.nodes],
        "edges": [_edge_to_dict(edge) for edge in scene.edges],
        "scene_tension": float(scene.scene_tension),
    }


def _scene_from_dict(data: dict[str, Any]) -> SceneGraph:
    return SceneGraph(
        scene_index=int(data["scene_index"]),
        narrative_time=float(data["narrative_time"]),
        act=int(data["act"]),
        nodes=[_character_from_dict(item) for item in data.get("nodes", [])],
        edges=[_edge_from_dict(item) for item in data.get("edges", [])],
        scene_tension=float(data["scene_tension"]),
    )


def film_to_dict(film: FilmGraphSequence) -> dict[str, Any]:
    """Convert a FilmGraphSequence into a JSON-serializable dictionary."""
    return {
        "imdb_title_id": film.imdb_title_id,
        "title": film.title,
        "genre": film.genre.value,
        "rating": float(film.rating),
        "scenes": [_scene_to_dict(scene) for scene in film.scenes],
    }


def film_from_dict(data: dict[str, Any]) -> FilmGraphSequence:
    """Reconstruct a FilmGraphSequence from a serialized dictionary."""
    return FilmGraphSequence(
        imdb_title_id=str(data["imdb_title_id"]),
        title=str(data["title"]),
        genre=Genre(str(data["genre"])),
        rating=float(data["rating"]),
        scenes=[_scene_from_dict(item) for item in data.get("scenes", [])],
    )


def save_corpus_jsonl(films: Iterable[FilmGraphSequence], path: str | Path) -> Path:
    """Serialize an iterable of FilmGraphSequence objects to JSONL (or .jsonl.gz)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.suffix == ".gz" else open
    with opener(out_path, mode="wt", encoding="utf-8", newline="\n") as handle:
        for film in films:
            handle.write(json.dumps(film_to_dict(film), ensure_ascii=False) + "\n")
    return out_path


def load_corpus_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
    allowed_root: Path | None = None,
) -> list[FilmGraphSequence]:
    """Load FilmGraphSequence objects from a JSONL (or .jsonl.gz) file."""
    resolved = validate_input_path(Path(path), allowed_root=allowed_root)
    opener = gzip.open if resolved.suffix == ".gz" else open
    films: list[FilmGraphSequence] = []
    with opener(resolved, mode="rt", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on line {line_no} of {resolved}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {resolved}")
            films.append(film_from_dict(record))
            if limit is not None and len(films) >= limit:
                break
    return films


# ---------------------------------------------------------------------------
# Strict LLM response schema types & validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedCharacter:
    """Validated per-scene character attributes extracted by an LLM."""

    name: str
    valence: float
    agency: float
    presence: float = 1.0
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedRelationship:
    """Validated per-scene directed relationship extracted by an LLM."""

    source: str
    target: str
    edge_type: EdgeType
    sign: int
    intensity: float
    power_asymmetry: float


@dataclass(frozen=True)
class SceneExtractionResult:
    """Validated structured output from a single scene LLM extraction call."""

    characters: list[ExtractedCharacter]
    relationships: list[ExtractedRelationship]
    aliases: dict[str, str] = field(default_factory=dict)
    scene_tension: float | None = None


def _require_finite_float(
    value: Any,
    field_name: str,
    low: float,
    high: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LLMExtractionError(f"Field '{field_name}' must be a number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise LLMExtractionError(f"Field '{field_name}' must be finite, got {value!r}")
    return float(np.clip(num, low, high))


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _parse_and_validate_scene_response(raw_text: str) -> SceneExtractionResult:
    """Strictly parse and validate an LLM JSON response for one screenplay scene."""
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise LLMExtractionError("Empty LLM response")
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMExtractionError(f"Malformed JSON from LLM: {exc}") from exc

    if not isinstance(payload, dict):
        raise LLMExtractionError(f"Expected top-level JSON object, got {type(payload).__name__}")

    raw_chars = payload.get("characters")
    raw_rels = payload.get("relationships")
    if not isinstance(raw_chars, list) or not isinstance(raw_rels, list):
        raise LLMExtractionError("JSON must contain 'characters' and 'relationships' lists")

    alias_map: dict[str, str] = {}
    raw_aliases = payload.get("aliases", {})
    if raw_aliases is not None:
        if not isinstance(raw_aliases, dict):
            raise LLMExtractionError("'aliases' must be a JSON object mapping alias -> canonical name")
        for alias_key, canonical_val in raw_aliases.items():
            if not isinstance(alias_key, str) or not isinstance(canonical_val, str):
                raise LLMExtractionError("All alias keys and values must be strings")
            a_norm = normalize_name(alias_key)
            c_norm = normalize_name(canonical_val)
            if a_norm and c_norm:
                alias_map[a_norm] = c_norm

    scene_tension: float | None = None
    if "scene_tension" in payload and payload["scene_tension"] is not None:
        scene_tension = _require_finite_float(payload["scene_tension"], "scene_tension", 0.0, 1.0)

    characters: list[ExtractedCharacter] = []
    for item in raw_chars:
        if not isinstance(item, dict):
            raise LLMExtractionError("Each item in 'characters' must be a JSON object")
        raw_name = item.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise LLMExtractionError("Character 'name' must be a non-empty string")
        name = raw_name.strip()
        valence = _require_finite_float(item.get("valence"), "valence", -1.0, 1.0)
        agency = _require_finite_float(item.get("agency"), "agency", 0.0, 1.0)
        presence = (
            _require_finite_float(item["presence"], "presence", 0.0, 1.0)
            if "presence" in item and item["presence"] is not None
            else 1.0
        )
        char_aliases_raw = item.get("aliases", [])
        if char_aliases_raw is None:
            char_aliases_raw = []
        if not isinstance(char_aliases_raw, list) or not all(
            isinstance(a, str) for a in char_aliases_raw
        ):
            raise LLMExtractionError("Character 'aliases' must be a list of strings")
        char_aliases = tuple(a.strip() for a in char_aliases_raw if a.strip())
        canon_norm = normalize_name(name)
        for alias in char_aliases:
            a_norm = normalize_name(alias)
            if a_norm and canon_norm:
                alias_map[a_norm] = canon_norm
        characters.append(
            ExtractedCharacter(
                name=name,
                valence=valence,
                agency=agency,
                presence=presence,
                aliases=char_aliases,
            )
        )

    relationships: list[ExtractedRelationship] = []
    for item in raw_rels:
        if not isinstance(item, dict):
            raise LLMExtractionError("Each item in 'relationships' must be a JSON object")
        source = item.get("source")
        target = item.get("target")
        if not isinstance(source, str) or not source.strip():
            raise LLMExtractionError("Relationship 'source' must be a non-empty string")
        if not isinstance(target, str) or not target.strip():
            raise LLMExtractionError("Relationship 'target' must be a non-empty string")

        raw_edge_type = item.get("edge_type")
        if not isinstance(raw_edge_type, str):
            raise LLMExtractionError("Relationship 'edge_type' must be a string")
        edge_type = _VALID_EDGE_TYPES.get(raw_edge_type.strip().lower())
        if edge_type is None:
            raise LLMExtractionError(
                f"Invalid edge_type {raw_edge_type!r}; expected one of {sorted(_VALID_EDGE_TYPES)}"
            )

        raw_sign = item.get("sign")
        if isinstance(raw_sign, bool) or not isinstance(raw_sign, int) or raw_sign not in (-1, 1):
            raise LLMExtractionError(f"Relationship 'sign' must be -1 or 1, got {raw_sign!r}")

        intensity = _require_finite_float(item.get("intensity"), "intensity", 0.0, 1.0)
        power_asymmetry = _require_finite_float(
            item.get("power_asymmetry", 0.0), "power_asymmetry", -1.0, 1.0
        )

        relationships.append(
            ExtractedRelationship(
                source=source.strip(),
                target=target.strip(),
                edge_type=edge_type,
                sign=raw_sign,
                intensity=intensity,
                power_asymmetry=power_asymmetry,
            )
        )

    return SceneExtractionResult(
        characters=characters,
        relationships=relationships,
        aliases=alias_map,
        scene_tension=scene_tension,
    )


# ---------------------------------------------------------------------------
# OpenAI-compatible LLM Screenplay Extractor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMExtractorConfig:
    """Configuration for an OpenAI-compatible HTTP LLM screenplay extractor."""

    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen2.5-14B-Instruct"
    api_key: str = "EMPTY"
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.0
    temperature: float = 0.0
    max_tokens: int = 1024
    max_scene_chars: int = 4000
    fallback_to_heuristics: bool = True
    scenes_per_window: int = 1
    max_workers: int = 1


def _extract_parsed_scenes_from_source(
    source: str | Path | dict[str, Any],
    *,
    allowed_root: Path | None = None,
) -> list[ParsedScene]:
    """Mirror screenplay_parser.py scene segmentation so LLM scenes align 1-to-1."""
    payload: dict[str, Any] | None = None
    raw_text: str | None = None

    if isinstance(source, Path):
        resolved = validate_input_path(source, allowed_root=allowed_root)
        content = resolved.read_text(encoding="utf-8", errors="replace")
        if resolved.suffix.lower() == ".json":
            loaded = json.loads(content)
            if isinstance(loaded, dict):
                payload = loaded
            else:
                raise ValueError(f"Expected JSON object in {resolved}")
        else:
            raw_text = content
    elif isinstance(source, dict):
        payload = source
    elif isinstance(source, str):
        raw_text = source
    else:
        raise TypeError(f"Unsupported screenplay source type: {type(source).__name__}")

    if payload is not None:
        if isinstance(payload.get("scenes"), list):
            return _parse_structured_scenes(payload["scenes"])
        if isinstance(payload.get("script"), str):
            return _parse_raw_script_text(payload["script"])
        if isinstance(payload.get("text"), str):
            return _parse_raw_script_text(payload["text"])
        return []
    return _parse_raw_script_text(raw_text or "")


def _format_scene_prompt(
    scene: ParsedScene,
    *,
    film_title: str = "",
    known_cast: list[str] | None = None,
    max_chars: int = 4000,
) -> str:
    lines: list[str] = []
    if film_title:
        lines.append(f"Film: {film_title}")
    if known_cast:
        lines.append("Known cast characters: " + ", ".join(known_cast[:16]))
    lines.append(f"Scene {scene.scene_index}: {scene.heading}")
    if scene.stage_directions:
        lines.append("Stage directions:")
        for direction in scene.stage_directions:
            lines.append(f"  {direction}")
    if scene.utterances:
        lines.append("Dialogue:")
        for utt in scene.utterances:
            lines.append(f"  {utt.speaker}: {utt.text}")
    prompt = "\n".join(lines)
    if len(prompt) > max_chars:
        prompt = prompt[: max_chars - 3] + "..."
    return prompt


class LLMScreenplayExtractor:
    """Extract per-scene character states, aliases, and relationships via an OpenAI-compatible LLM.

    Uses Python stdlib ``urllib.request`` with zero third-party HTTP dependencies.
    Automatically falls back to ``screenplay_parser.py`` heuristics when the LLM
    server is unreachable or repeatedly returns invalid JSON.
    """

    def __init__(
        self,
        config: LLMExtractorConfig | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_backoff_seconds: float | None = None,
        fallback_to_heuristics: bool | None = None,
        scenes_per_window: int | None = None,
        max_workers: int | None = None,
    ) -> None:
        base = config or LLMExtractorConfig()
        self.config = LLMExtractorConfig(
            base_url=base_url if base_url is not None else base.base_url,
            model=model if model is not None else base.model,
            api_key=api_key if api_key is not None else base.api_key,
            timeout_seconds=timeout_seconds if timeout_seconds is not None else base.timeout_seconds,
            max_retries=max_retries if max_retries is not None else base.max_retries,
            retry_backoff_seconds=(
                retry_backoff_seconds
                if retry_backoff_seconds is not None
                else base.retry_backoff_seconds
            ),
            temperature=base.temperature,
            max_tokens=base.max_tokens,
            max_scene_chars=base.max_scene_chars,
            fallback_to_heuristics=(
                fallback_to_heuristics
                if fallback_to_heuristics is not None
                else base.fallback_to_heuristics
            ),
            scenes_per_window=max(
                1, scenes_per_window if scenes_per_window is not None else base.scenes_per_window
            ),
            max_workers=max(1, max_workers if max_workers is not None else base.max_workers),
        )
        self._stats_lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "scenes_total": 0,
            "scenes_llm_ok": 0,
            "scenes_fallback": 0,
            "retries_used": 0,
            "last_error": None,
        }

    @property
    def _completions_url(self) -> str:
        stripped = self.config.base_url.rstrip("/")
        if stripped.endswith("/chat/completions"):
            return stripped
        return f"{stripped}/chat/completions"

    @property
    def _models_url(self) -> str:
        stripped = self.config.base_url.rstrip("/")
        if stripped.endswith("/chat/completions"):
            stripped = stripped[: -len("/chat/completions")]
        return f"{stripped}/models"

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def is_available(self, timeout_seconds: float = 2.0) -> bool:
        """Return True if the configured OpenAI-compatible server responds on /models."""
        req = urllib_request.Request(
            self._models_url,
            headers=self._build_headers(),
            method="GET",
        )
        try:
            with urllib_request.urlopen(req, timeout=timeout_seconds) as resp:
                return 200 <= int(getattr(resp, "status", 200)) < 300
        except (urllib_error.URLError, TimeoutError, OSError):
            return False

    def _call_chat_completion(
        self, messages: list[dict[str, str]], *, max_tokens_scale: int = 1
    ) -> str:
        body = json.dumps(
            {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": min(8192, self.config.max_tokens * max(1, max_tokens_scale)),
                "response_format": {"type": "json_object"},
                "messages": messages,
            }
        ).encode("utf-8")

        req = urllib_request.Request(
            self._completions_url,
            data=body,
            headers=self._build_headers(),
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw_bytes = resp.read()
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            raise LLMExtractionError(f"LLM endpoint unreachable ({self._completions_url}): {exc}") from exc

        try:
            envelope = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise LLMExtractionError(f"Invalid HTTP JSON envelope from LLM endpoint: {exc}") from exc

        try:
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMExtractionError(f"Unexpected OpenAI response envelope: {envelope!r}") from exc

        if not isinstance(content, str):
            raise LLMExtractionError(f"Expected string message content, got {type(content).__name__}")
        return content

    def extract_scene(
        self,
        scene: ParsedScene,
        *,
        film_title: str = "",
        known_cast: list[str] | None = None,
    ) -> SceneExtractionResult:
        """Call the LLM for one scene with bounded retries and strict JSON validation."""
        user_prompt = _format_scene_prompt(
            scene,
            film_title=film_title,
            known_cast=known_cast,
            max_chars=self.config.max_scene_chars,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        last_exc: Exception | None = None
        total_attempts = 1 + max(0, self.config.max_retries)
        for attempt in range(total_attempts):
            if attempt > 0:
                self.stats["retries_used"] += 1
                if self.config.retry_backoff_seconds > 0:
                    time.sleep(self.config.retry_backoff_seconds * attempt)
            try:
                raw_content = self._call_chat_completion(messages)
                return _parse_and_validate_scene_response(raw_content)
            except LLMExtractionError as exc:
                last_exc = exc
                self.stats["last_error"] = str(exc)
                # Append a brief schema-repair instruction for subsequent parse retries
                if attempt + 1 < total_attempts and "unreachable" not in str(exc).lower():
                    messages = [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed validation ({exc}). "
                                "Return ONLY a valid JSON object matching the required schema."
                            ),
                        },
                    ]
                elif "unreachable" in str(exc).lower():
                    # Endpoint is unreachable; do not spin unnecessary retries
                    break

        assert last_exc is not None
        raise last_exc

    def extract_scene_window(
        self,
        scenes: list[ParsedScene],
        *,
        film_title: str = "",
        known_cast: list[str] | None = None,
    ) -> list[SceneExtractionResult | None]:
        """Extract several scenes in ONE LLM call; returns per-scene results (None if missing/invalid)."""
        per_scene_chars = max(800, self.config.max_scene_chars // 2)
        parts: list[str] = []
        if film_title:
            parts.append(f"Film: {film_title}")
        if known_cast:
            parts.append("Known cast characters: " + ", ".join(known_cast[:16]))
        for sc in scenes:
            parts.append(
                f"=== SCENE {sc.scene_index} ===\n"
                + _format_scene_prompt(sc, max_chars=per_scene_chars)
            )
        messages = [
            {"role": "system", "content": _WINDOW_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(parts)},
        ]
        results: dict[int, SceneExtractionResult] = {}
        for attempt in range(1 + max(0, self.config.max_retries)):
            if attempt > 0:
                self._bump("retries_used")
                if self.config.retry_backoff_seconds > 0:
                    time.sleep(self.config.retry_backoff_seconds * attempt)
            try:
                raw = self._call_chat_completion(messages, max_tokens_scale=len(scenes))
                payload = json.loads(_strip_json_fences(raw))
                items = payload.get("scenes") if isinstance(payload, dict) else payload
                if not isinstance(items, list):
                    raise LLMExtractionError("Window response must contain a 'scenes' list")
                for pos, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("scene_index")
                    if not isinstance(idx, int) or isinstance(idx, bool):
                        idx = scenes[pos].scene_index if pos < len(scenes) else None
                    if idx is None or idx in results:
                        continue
                    try:
                        results[idx] = _parse_and_validate_scene_response(json.dumps(item))
                    except LLMExtractionError as exc:
                        self.stats["last_error"] = str(exc)
                if all(sc.scene_index in results for sc in scenes):
                    break
            except (LLMExtractionError, json.JSONDecodeError) as exc:
                self.stats["last_error"] = str(exc)
                if "unreachable" in str(exc).lower():
                    raise
        return [results.get(sc.scene_index) for sc in scenes]

    def _bump(self, key: str, amount: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] += amount

    def _prefetch_scenes(
        self,
        parsed_scenes: list[ParsedScene],
        *,
        film_title: str,
        known_cast: list[str] | None,
    ) -> dict[int, SceneExtractionResult | LLMExtractionError]:
        """Run windowed (and concurrent) LLM calls; map scene position -> result or error."""
        win = self.config.scenes_per_window
        windows = [
            list(range(start, min(start + win, len(parsed_scenes))))
            for start in range(0, len(parsed_scenes), win)
        ]
        out: dict[int, SceneExtractionResult | LLMExtractionError] = {}

        def _run(positions: list[int]) -> dict[int, SceneExtractionResult | LLMExtractionError]:
            local: dict[int, SceneExtractionResult | LLMExtractionError] = {}
            batch = [parsed_scenes[p] for p in positions]
            window_results: list[SceneExtractionResult | None] = [None] * len(batch)
            try:
                if len(batch) > 1:
                    window_results = self.extract_scene_window(
                        batch, film_title=film_title, known_cast=known_cast
                    )
            except LLMExtractionError as exc:
                for p in positions:
                    local[p] = exc
                return local
            for p, res in zip(positions, window_results):
                if res is not None:
                    local[p] = res
                    continue
                try:  # single-scene repair call for anything the window missed
                    local[p] = self.extract_scene(
                        parsed_scenes[p], film_title=film_title, known_cast=known_cast
                    )
                except LLMExtractionError as exc:
                    local[p] = exc
            return local

        if self.config.max_workers > 1 and len(windows) > 1:
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                for part in pool.map(_run, windows):
                    out.update(part)
        else:
            for w in windows:
                out.update(_run(w))
        return out

    def extract_corpus(
        self,
        records: Iterable[dict[str, Any]],
        *,
        imdb_index: ImdbEntityIndex | None = None,
        checkpoint_path: str | Path | None = None,
        resume: bool = True,
        max_workers: int | None = None,
    ) -> list[FilmGraphSequence]:
        """Extract many films concurrently with an append-only JSONL checkpoint.

        Each finished film is flushed immediately as one JSON line (with a ``_key`` field),
        so an interrupted run resumes without redoing completed films.
        """
        workers = max(1, max_workers if max_workers is not None else self.config.max_workers)
        keyed: list[tuple[str, dict[str, Any]]] = []
        for i, rec in enumerate(records):
            key = str(rec.get("imdb_title_id") or rec.get("title") or f"record-{i}")
            keyed.append((key, rec))

        done: dict[str, FilmGraphSequence] = {}
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            if resume and ckpt.exists():
                with ckpt.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:  # tolerate a torn final line from a killed run
                            rec = json.loads(line)
                            done[str(rec["_key"])] = film_from_dict(rec)
                        except (json.JSONDecodeError, KeyError, ValueError):
                            continue
            elif not resume:
                ckpt.write_text("", encoding="utf-8")
        self.stats["films_resumed"] = len(done)

        write_lock = threading.Lock()
        pending = [(k, r) for k, r in keyed if k not in done]

        def _one(key: str, rec: dict[str, Any]) -> tuple[str, FilmGraphSequence]:
            film = self.extract_film(rec, imdb_index=imdb_index)
            if ckpt is not None:
                line = json.dumps({**film_to_dict(film), "_key": key}, ensure_ascii=False)
                with write_lock, ckpt.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(line + "\n")
                    fh.flush()
            return key, film

        if workers == 1:
            for k, r in pending:
                key, film = _one(k, r)
                done[key] = film
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_one, k, r) for k, r in pending]
                for fut in as_completed(futures):
                    key, film = fut.result()
                    done[key] = film
        return [done[k] for k, _ in keyed if k in done]

    def extract_film(
        self,
        source: str | Path | dict[str, Any],
        *,
        imdb_index: ImdbEntityIndex | None = None,
        title: str | None = None,
        imdb_title_id: str | None = None,
        genre: Genre | None = None,
        rating: float | None = None,
        allowed_root: Path | None = None,
    ) -> FilmGraphSequence:
        """Extract a FilmGraphSequence using the LLM, falling back to heuristics per scene."""
        heuristic_film = parse_screenplay_to_film_graph(
            source,
            imdb_index=imdb_index,
            title=title,
            imdb_title_id=imdb_title_id,
            genre=genre,
            rating=rating,
            allowed_root=allowed_root,
        )
        parsed_scenes = _extract_parsed_scenes_from_source(source, allowed_root=allowed_root)
        if not parsed_scenes or len(parsed_scenes) != len(heuristic_film.scenes):
            return heuristic_film

        imdb_record = (
            imdb_index.get_by_id(heuristic_film.imdb_title_id)
            if imdb_index is not None
            else None
        )
        known_cast: list[str] = []
        if imdb_record is not None:
            for member in imdb_record.cast:
                if member.characters:
                    known_cast.append(member.characters[0])

        # Build baseline character lookup from heuristic scenes
        known_char_meta: dict[str, tuple[str, str, int, str | None]] = {}
        next_fallback_rank = 1
        for h_scene in heuristic_film.scenes:
            for node in h_scene.nodes:
                norm = normalize_name(node.name)
                if norm and norm not in known_char_meta:
                    known_char_meta[norm] = (
                        node.character_id,
                        node.archetype,
                        node.billing_rank,
                        node.imdb_person_id,
                    )
                    next_fallback_rank = max(next_fallback_rank, node.billing_rank + 1)

        global_aliases: dict[str, str] = {}

        def _canonical_norm(raw_name: str, local_aliases: dict[str, str]) -> str:
            norm = normalize_name(raw_name)
            seen: set[str] = set()
            while norm and norm not in seen:
                seen.add(norm)
                nxt = local_aliases.get(norm) or global_aliases.get(norm)
                if not nxt or nxt == norm:
                    break
                norm = nxt
            return norm

        def _resolve_meta(canon_norm: str) -> tuple[str, str, int, str | None]:
            nonlocal next_fallback_rank
            if canon_norm in known_char_meta:
                return known_char_meta[canon_norm]
            cast_match = (
                imdb_index.resolve_character(heuristic_film.imdb_title_id, canon_norm)
                if imdb_index is not None and imdb_record is not None
                else None
            )
            if cast_match is not None:
                meta = (
                    cast_match.imdb_person_id,
                    _ARCHETYPES_BY_RANK[min(cast_match.billing_rank - 1, len(_ARCHETYPES_BY_RANK) - 1)],
                    cast_match.billing_rank,
                    cast_match.imdb_person_id,
                )
            else:
                rank = next_fallback_rank
                next_fallback_rank += 1
                meta = (
                    f"c{rank - 1}",
                    _ARCHETYPES_BY_RANK[min(rank - 1, len(_ARCHETYPES_BY_RANK) - 1)],
                    rank,
                    None,
                )
            known_char_meta[canon_norm] = meta
            return meta

        upgraded_scenes: list[SceneGraph] = []
        endpoint_down = False

        prefetched: dict[int, SceneExtractionResult | LLMExtractionError] | None = None
        if self.config.scenes_per_window > 1 or self.config.max_workers > 1:
            prefetched = self._prefetch_scenes(
                parsed_scenes, film_title=heuristic_film.title, known_cast=known_cast or None
            )

        for pos, (parsed_scene, h_scene) in enumerate(zip(parsed_scenes, heuristic_film.scenes)):
            self.stats["scenes_total"] += 1
            if endpoint_down and self.config.fallback_to_heuristics:
                self.stats["scenes_fallback"] += 1
                upgraded_scenes.append(h_scene)
                continue

            try:
                if prefetched is not None:
                    got = prefetched[pos]
                    if isinstance(got, LLMExtractionError):
                        raise got
                    extracted = got
                else:
                    extracted = self.extract_scene(
                        parsed_scene,
                        film_title=heuristic_film.title,
                        known_cast=known_cast or None,
                    )
            except LLMExtractionError as exc:
                if "unreachable" in str(exc).lower():
                    endpoint_down = True
                if not self.config.fallback_to_heuristics:
                    raise
                self.stats["scenes_fallback"] += 1
                upgraded_scenes.append(h_scene)
                continue

            # Update film-wide coreference alias table
            for alias_norm, canon_norm in extracted.aliases.items():
                if alias_norm != canon_norm:
                    global_aliases[alias_norm] = canon_norm

            # Merge characters by canonical ID
            nodes_by_cid: dict[str, CharacterNode] = {}
            for char in extracted.characters:
                canon_norm = _canonical_norm(char.name, extracted.aliases)
                if not canon_norm:
                    continue
                cid, archetype, rank, imdb_pid = _resolve_meta(canon_norm)
                if cid in nodes_by_cid:
                    existing = nodes_by_cid[cid]
                    nodes_by_cid[cid] = CharacterNode(
                        character_id=cid,
                        name=existing.name,
                        archetype=archetype,
                        billing_rank=rank,
                        valence=float(np.clip(0.5 * (existing.valence + char.valence), -1.0, 1.0)),
                        agency=float(np.clip(max(existing.agency, char.agency), 0.0, 1.0)),
                        presence=float(np.clip(max(existing.presence, char.presence), 0.0, 1.0)),
                        imdb_person_id=imdb_pid,
                        static_traits=existing.static_traits,
                    )
                else:
                    nodes_by_cid[cid] = CharacterNode(
                        character_id=cid,
                        name=char.name.title() if char.name.isupper() else char.name,
                        archetype=archetype,
                        billing_rank=rank,
                        valence=char.valence,
                        agency=char.agency,
                        presence=char.presence,
                        imdb_person_id=imdb_pid,
                        static_traits=_deterministic_traits(
                            f"{heuristic_film.imdb_title_id}:{cid}"
                        ),
                    )

            # If LLM returned no characters, fall back to heuristic scene
            if not nodes_by_cid:
                if not self.config.fallback_to_heuristics:
                    raise LLMExtractionError("LLM returned zero valid characters for scene")
                self.stats["scenes_fallback"] += 1
                upgraded_scenes.append(h_scene)
                continue

            edges_by_pair: dict[tuple[str, str], RelationshipEdge] = {}
            for rel in extracted.relationships:
                src_norm = _canonical_norm(rel.source, extracted.aliases)
                tgt_norm = _canonical_norm(rel.target, extracted.aliases)
                if not src_norm or not tgt_norm or src_norm == tgt_norm:
                    continue
                src_cid, src_arch, src_rank, src_pid = _resolve_meta(src_norm)
                tgt_cid, tgt_arch, tgt_rank, tgt_pid = _resolve_meta(tgt_norm)
                if src_cid == tgt_cid:
                    continue
                # Ensure endpoint characters exist as nodes in the scene
                if src_cid not in nodes_by_cid:
                    nodes_by_cid[src_cid] = CharacterNode(
                        character_id=src_cid,
                        name=rel.source.title() if rel.source.isupper() else rel.source,
                        archetype=src_arch,
                        billing_rank=src_rank,
                        valence=0.0,
                        agency=0.5,
                        presence=0.5,
                        imdb_person_id=src_pid,
                        static_traits=_deterministic_traits(
                            f"{heuristic_film.imdb_title_id}:{src_cid}"
                        ),
                    )
                if tgt_cid not in nodes_by_cid:
                    nodes_by_cid[tgt_cid] = CharacterNode(
                        character_id=tgt_cid,
                        name=rel.target.title() if rel.target.isupper() else rel.target,
                        archetype=tgt_arch,
                        billing_rank=tgt_rank,
                        valence=0.0,
                        agency=0.5,
                        presence=0.5,
                        imdb_person_id=tgt_pid,
                        static_traits=_deterministic_traits(
                            f"{heuristic_film.imdb_title_id}:{tgt_cid}"
                        ),
                    )
                edges_by_pair[(src_cid, tgt_cid)] = RelationshipEdge(
                    source_id=src_cid,
                    target_id=tgt_cid,
                    edge_type=rel.edge_type,
                    sign=rel.sign,
                    intensity=rel.intensity,
                    power_asymmetry=rel.power_asymmetry,
                )

            ordered_nodes = sorted(
                nodes_by_cid.values(), key=lambda n: (n.billing_rank, n.character_id)
            )
            upgraded_scenes.append(
                SceneGraph(
                    scene_index=h_scene.scene_index,
                    narrative_time=h_scene.narrative_time,
                    act=h_scene.act,
                    nodes=ordered_nodes,
                    edges=list(edges_by_pair.values()),
                    scene_tension=(
                        extracted.scene_tension
                        if extracted.scene_tension is not None
                        else h_scene.scene_tension
                    ),
                )
            )
            self.stats["scenes_llm_ok"] += 1

        return FilmGraphSequence(
            imdb_title_id=heuristic_film.imdb_title_id,
            title=heuristic_film.title,
            genre=heuristic_film.genre,
            rating=heuristic_film.rating,
            scenes=upgraded_scenes,
        )


__all__ = [
    "ExtractedCharacter",
    "ExtractedRelationship",
    "LLMExtractionError",
    "LLMExtractorConfig",
    "LLMScreenplayExtractor",
    "SceneExtractionResult",
    "film_from_dict",
    "film_to_dict",
    "load_corpus_jsonl",
    "save_corpus_jsonl",
]
