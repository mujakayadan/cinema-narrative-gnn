"""Unified MovieSum and STAGE screenplay parser and graph builder (T-003)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cinema_narrative_gnn.imdb_loader import (
    ImdbEntityIndex,
    normalize_imdb_genres,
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

_SCENE_HEADING_RE = re.compile(
    r"^\s*(?:INT\.?/EXT\.?|I/E|INT\.|EXT\.)\s+.+$",
    re.IGNORECASE,
)
_CUE_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
_NON_DIALOGUE_CUES = frozenset(
    {
        "CUT TO",
        "FADE IN",
        "FADE OUT",
        "FADE TO BLACK",
        "DISSOLVE TO",
        "SMASH CUT TO",
        "THE END",
        "CONTINUED",
        "MORE",
    }
)

_COOP_LEXICON = frozenset(
    {
        "help",
        "trust",
        "thank",
        "thanks",
        "agree",
        "save",
        "love",
        "friend",
        "ally",
        "together",
        "protect",
        "promise",
        "support",
        "team",
        "partner",
    }
)
_ADV_LEXICON = frozenset(
    {
        "betray",
        "betrayed",
        "lie",
        "lied",
        "kill",
        "hate",
        "threat",
        "shoot",
        "fight",
        "argue",
        "accuse",
        "deceive",
        "trap",
        "enemy",
        "steal",
        "traitor",
        "attack",
        "never",
    }
)
_MENTOR_LEXICON = frozenset(
    {"teach", "learn", "train", "advice", "warn", "master", "student", "listen", "remember"}
)
_KINSHIP_LEXICON = frozenset(
    {"father", "mother", "son", "daughter", "brother", "sister", "wife", "husband", "family"}
)
_DECEPTION_LEXICON = frozenset({"betray", "betrayed", "lie", "lied", "deceive", "trap", "traitor"})
_WORD_RE = re.compile(r"[a-z]+")

_ARCHETYPES_BY_RANK = ("protagonist", "mentor", "ally", "antagonist", "wildcard")


@dataclass
class ParsedUtterance:
    """Single speaker turn inside a screenplay scene."""

    speaker: str
    text: str


@dataclass
class ParsedScene:
    """Intermediate representation of a parsed screenplay scene."""

    scene_index: int
    heading: str
    utterances: list[ParsedUtterance] = field(default_factory=list)
    stage_directions: list[str] = field(default_factory=list)


def _act_for_tau(tau: float) -> int:
    if tau < 0.25:
        return 1
    if tau < 0.75:
        return 2
    return 3


def _clean_speaker_cue(raw_line: str) -> str:
    stripped = _CUE_SUFFIX_RE.sub("", raw_line.strip())
    return stripped.strip(" :")


def _is_character_cue(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 42:
        return False
    if _SCENE_HEADING_RE.match(stripped):
        return False
    cleaned = _clean_speaker_cue(stripped)
    if not cleaned or cleaned.upper() in _NON_DIALOGUE_CUES:
        return False
    if any(ch in cleaned for ch in ".!?"):
        return False
    letters = [ch for ch in cleaned if ch.isalpha()]
    return bool(letters) and all(ch.isupper() for ch in letters)


def _parse_raw_script_text(script_text: str) -> list[ParsedScene]:
    """Segment raw Fountain/Hollywood screenplay text into ParsedScene objects."""
    scenes: list[ParsedScene] = []
    current_scene: ParsedScene | None = None
    current_speaker: str | None = None

    for raw_line in script_text.splitlines():
        line = raw_line.strip()
        if not line:
            current_speaker = None
            continue

        if _SCENE_HEADING_RE.match(line):
            current_scene = ParsedScene(scene_index=len(scenes), heading=line)
            scenes.append(current_scene)
            current_speaker = None
            continue

        if current_scene is None:
            current_scene = ParsedScene(scene_index=0, heading="INT. OPENING - DAY")
            scenes.append(current_scene)

        if _is_character_cue(line):
            current_speaker = _clean_speaker_cue(line)
            continue

        if current_speaker is not None:
            current_scene.utterances.append(ParsedUtterance(speaker=current_speaker, text=line))
        else:
            current_scene.stage_directions.append(line)

    return [s for s in scenes if s.utterances or s.stage_directions]


def _parse_structured_scenes(raw_scenes: list[Any]) -> list[ParsedScene]:
    """Parse MovieSum or STAGE structured scene lists into ParsedScene objects."""
    scenes: list[ParsedScene] = []
    for idx, item in enumerate(raw_scenes):
        if isinstance(item, str):
            sub_scenes = _parse_raw_script_text(item)
            for sub in sub_scenes:
                sub.scene_index = len(scenes)
                scenes.append(sub)
            continue
        if not isinstance(item, dict):
            continue

        heading = str(item.get("heading") or item.get("scene_heading") or f"SCENE {idx + 1}")
        utterances: list[ParsedUtterance] = []
        raw_utts = item.get("utterances") or item.get("dialogue") or []
        for utt in raw_utts:
            if isinstance(utt, dict):
                speaker = _clean_speaker_cue(str(utt.get("speaker") or utt.get("character") or ""))
                text = str(utt.get("text") or utt.get("line") or "").strip()
                if speaker and text:
                    utterances.append(ParsedUtterance(speaker=speaker, text=text))

        raw_stage = item.get("stage_directions") or item.get("action") or []
        if isinstance(raw_stage, str):
            stage_directions = [raw_stage] if raw_stage.strip() else []
        elif isinstance(raw_stage, list):
            stage_directions = [str(s).strip() for s in raw_stage if str(s).strip()]
        else:
            stage_directions = []

        if "text" in item and not utterances and not stage_directions:
            sub_scenes = _parse_raw_script_text(str(item["text"]))
            for sub in sub_scenes:
                sub.scene_index = len(scenes)
                scenes.append(sub)
            continue

        if utterances or stage_directions:
            scenes.append(
                ParsedScene(
                    scene_index=len(scenes),
                    heading=heading,
                    utterances=utterances,
                    stage_directions=stage_directions,
                )
            )
    return scenes


def _score_text_tokens(text: str) -> tuple[float, float, dict[str, int]]:
    words = _WORD_RE.findall(text.lower())
    if not words:
        return 0.0, 0.2, {"coop": 0, "adv": 0, "mentor": 0, "kinship": 0, "deception": 0}

    coop = sum(1 for w in words if w in _COOP_LEXICON)
    adv = sum(1 for w in words if w in _ADV_LEXICON)
    mentor = sum(1 for w in words if w in _MENTOR_LEXICON)
    kinship = sum(1 for w in words if w in _KINSHIP_LEXICON)
    deception = sum(1 for w in words if w in _DECEPTION_LEXICON)

    valence = float(np.clip((coop - adv) / max(coop + adv, 1), -1.0, 1.0))
    tension = float(np.clip(0.2 + 0.18 * adv + 0.05 * len(words) / 20.0, 0.05, 1.0))
    counts = {
        "coop": coop,
        "adv": adv,
        "mentor": mentor,
        "kinship": kinship,
        "deception": deception,
    }
    return valence, tension, counts


def _infer_edge_type_and_sign(counts: dict[str, int], source_rank: int, target_rank: int) -> tuple[EdgeType, int]:
    if counts["deception"] > 0:
        return EdgeType.DECEPTION, -1
    if counts["adv"] > counts["coop"]:
        return EdgeType.RIVAL, -1
    if counts["kinship"] > 0:
        return EdgeType.KINSHIP, 1
    if counts["mentor"] > 0 and source_rank != target_rank:
        return EdgeType.MENTOR, 1
    if counts["coop"] > 0:
        return EdgeType.ALLY, 1
    return EdgeType.NEUTRAL, 1


def _deterministic_traits(key: str) -> tuple[float, ...]:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return tuple(round((b / 255.0) * 2.0 - 1.0, 4) for b in digest[:4])


def parse_screenplay_to_film_graph(
    source: str | Path | dict[str, Any],
    *,
    imdb_index: ImdbEntityIndex | None = None,
    title: str | None = None,
    imdb_title_id: str | None = None,
    genre: Genre | None = None,
    rating: float | None = None,
    allowed_root: Path | None = None,
) -> FilmGraphSequence:
    """Parse a MovieSum/STAGE dict, raw script text, or file into a FilmGraphSequence."""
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
        if title is None:
            title = resolved.stem.replace("_", " ")
    elif isinstance(source, dict):
        payload = source
    elif isinstance(source, str):
        raw_text = source
    else:
        raise TypeError(f"Unsupported screenplay source type: {type(source).__name__}")

    if payload is not None:
        title = title or str(
            payload.get("title")
            or payload.get("movie_name")
            or payload.get("film_id")
            or "Untitled Film"
        )
        imdb_title_id = imdb_title_id or payload.get("imdb_id") or payload.get("imdb_title_id")
        if genre is None and payload.get("genre"):
            _, genre = normalize_imdb_genres(str(payload["genre"]))

        if isinstance(payload.get("scenes"), list):
            parsed_scenes = _parse_structured_scenes(payload["scenes"])
        elif isinstance(payload.get("script"), str):
            parsed_scenes = _parse_raw_script_text(payload["script"])
        elif isinstance(payload.get("text"), str):
            parsed_scenes = _parse_raw_script_text(payload["text"])
        else:
            parsed_scenes = []
    else:
        title = title or "Untitled Film"
        parsed_scenes = _parse_raw_script_text(raw_text or "")

    # Align with IMDb entity index when available
    imdb_record = None
    if imdb_index is not None:
        if imdb_title_id:
            imdb_record = imdb_index.get_by_id(imdb_title_id)
        if imdb_record is None and title:
            imdb_record = imdb_index.lookup_by_title(title)

    resolved_title = imdb_record.title if imdb_record else title
    resolved_tid = imdb_record.imdb_title_id if imdb_record else (
        imdb_title_id or f"tt_synth_{hashlib.sha256(resolved_title.encode('utf-8')).hexdigest()[:7]}"
    )
    resolved_genre = genre or (imdb_record.primary_genre if imdb_record else Genre.DRAMA)
    resolved_rating = rating if rating is not None else (imdb_record.rating if imdb_record else 7.0)

    # First pass: collect speaker frequencies to assign fallback billing ranks
    speaker_counts: dict[str, int] = {}
    for scene in parsed_scenes:
        for utt in scene.utterances:
            norm = normalize_name(utt.speaker)
            if norm:
                speaker_counts[norm] = speaker_counts.get(norm, 0) + 1

    ranked_speakers = sorted(speaker_counts.items(), key=lambda item: (-item[1], item[0]))
    fallback_rank = {norm: idx + 1 for idx, (norm, _) in enumerate(ranked_speakers)}

    char_meta: dict[str, tuple[str, str, int, str | None]] = {}
    for norm, _ in ranked_speakers:
        cast_match = (
            imdb_index.resolve_character(resolved_tid, norm)
            if imdb_index is not None and imdb_record is not None
            else None
        )
        if cast_match is not None:
            cid = cast_match.imdb_person_id
            rank = cast_match.billing_rank
            imdb_pid: str | None = cast_match.imdb_person_id
        else:
            rank = fallback_rank[norm]
            cid = f"c{rank - 1}"
            imdb_pid = None
        archetype = _ARCHETYPES_BY_RANK[min(rank - 1, len(_ARCHETYPES_BY_RANK) - 1)]
        char_meta[norm] = (cid, archetype, rank, imdb_pid)

    total_scenes = len(parsed_scenes)
    scene_graphs: list[SceneGraph] = []

    for idx, parsed in enumerate(parsed_scenes):
        tau = idx / max(total_scenes - 1, 1)
        act = _act_for_tau(tau)

        speaker_texts: dict[str, list[str]] = {}
        speaker_display: dict[str, str] = {}
        for utt in parsed.utterances:
            norm = normalize_name(utt.speaker)
            if not norm:
                continue
            speaker_texts.setdefault(norm, []).append(utt.text)
            speaker_display.setdefault(norm, utt.speaker.title())

        scene_body = " ".join(
            [utt.text for utt in parsed.utterances] + parsed.stage_directions
        )
        _, scene_tension, scene_counts = _score_text_tokens(scene_body)

        total_utts = max(len(parsed.utterances), 1)
        nodes: list[CharacterNode] = []
        active_norms = list(speaker_texts.keys())
        node_valence: dict[str, float] = {}
        node_agency: dict[str, float] = {}

        for norm in active_norms:
            cid, archetype, rank, imdb_pid = char_meta[norm]
            combined = " ".join(speaker_texts[norm])
            val, _, _ = _score_text_tokens(combined)
            agency = float(np.clip(len(speaker_texts[norm]) / total_utts, 0.1, 1.0))
            node_valence[norm] = val
            node_agency[norm] = agency
            nodes.append(
                CharacterNode(
                    character_id=cid,
                    name=speaker_display[norm],
                    archetype=archetype,
                    billing_rank=rank,
                    valence=val,
                    agency=agency,
                    presence=1.0,
                    imdb_person_id=imdb_pid,
                    static_traits=_deterministic_traits(f"{resolved_tid}:{cid}"),
                )
            )

        edges: list[RelationshipEdge] = []
        for i in range(len(active_norms)):
            for j in range(i + 1, len(active_norms)):
                u_norm = active_norms[i]
                v_norm = active_norms[j]
                u_cid, _, u_rank, _ = char_meta[u_norm]
                v_cid, _, v_rank, _ = char_meta[v_norm]
                pair_text = " ".join(speaker_texts[u_norm] + speaker_texts[v_norm] + parsed.stage_directions)
                _, _, pair_counts = _score_text_tokens(pair_text)
                if sum(pair_counts.values()) == 0:
                    pair_counts = scene_counts

                edge_type, sign = _infer_edge_type_and_sign(pair_counts, u_rank, v_rank)
                intensity = float(np.clip(0.35 + 0.15 * sum(pair_counts.values()), 0.2, 1.0))
                asymmetry = float(np.clip(node_agency[u_norm] - node_agency[v_norm], -1.0, 1.0))
                edges.append(
                    RelationshipEdge(
                        source_id=u_cid,
                        target_id=v_cid,
                        edge_type=edge_type,
                        sign=sign,
                        intensity=intensity,
                        power_asymmetry=asymmetry,
                    )
                )

        scene_graphs.append(
            SceneGraph(
                scene_index=idx,
                narrative_time=float(tau),
                act=act,
                nodes=nodes,
                edges=edges,
                scene_tension=scene_tension,
            )
        )

    return FilmGraphSequence(
        imdb_title_id=resolved_tid,
        title=resolved_title,
        genre=resolved_genre,
        rating=resolved_rating,
        scenes=scene_graphs,
    )


def load_stage_jsonl(
    path: Path,
    *,
    imdb_index: ImdbEntityIndex | None = None,
    limit: int | None = None,
    allowed_root: Path | None = None,
) -> list[FilmGraphSequence]:
    """Stream a STAGE-formatted JSONL corpus into FilmGraphSequence objects."""
    resolved = validate_input_path(path, allowed_root=allowed_root)
    films: list[FilmGraphSequence] = []
    with resolved.open("rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                continue
            films.append(parse_screenplay_to_film_graph(record, imdb_index=imdb_index))
            if limit is not None and len(films) >= limit:
                break
    return films


def load_moviesum_json(
    path: Path,
    *,
    imdb_index: ImdbEntityIndex | None = None,
    limit: int | None = None,
    allowed_root: Path | None = None,
) -> list[FilmGraphSequence]:
    """Load a MovieSum JSON or JSONL file into FilmGraphSequence objects."""
    resolved = validate_input_path(path, allowed_root=allowed_root)
    content = resolved.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return []

    records: list[dict[str, Any]] = []
    if content.startswith("["):
        loaded = json.loads(content)
        records = [item for item in loaded if isinstance(item, dict)]
    elif content.startswith("{") and "\n{" not in content:
        loaded = json.loads(content)
        if isinstance(loaded, dict):
            records = [loaded]
    else:
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                records.append(item)

    if limit is not None:
        records = records[:limit]

    return [parse_screenplay_to_film_graph(rec, imdb_index=imdb_index) for rec in records]
