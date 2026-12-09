"""Streaming IMDb TSV loader and canonical entity index (T-002)."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from cinema_narrative_gnn.schema import Genre

_IMDB_NULL = r"\N"
_MAX_LINE_BYTES = 1_048_576  # 1 MiB per TSV line guard against malformed inputs
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_GENRE_PRIORITY: tuple[tuple[str, Genre], ...] = (
    ("film-noir", Genre.TRAGEDY),
    ("tragedy", Genre.TRAGEDY),
    ("war", Genre.TRAGEDY),
    ("sci-fi", Genre.SCIFI),
    ("scifi", Genre.SCIFI),
    ("crime", Genre.HEIST),
    ("thriller", Genre.THRILLER),
    ("mystery", Genre.THRILLER),
    ("horror", Genre.THRILLER),
    ("comedy", Genre.COMEDY),
    ("drama", Genre.DRAMA),
    ("action", Genre.THRILLER),
    ("adventure", Genre.SCIFI),
)


def normalize_name(text: str) -> str:
    """Normalize a title or character name for deterministic matching."""
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def normalize_imdb_genres(raw_genres: str | None) -> tuple[tuple[str, ...], Genre]:
    """Parse IMDb comma-separated genres and map to a canonical Genre."""
    if not raw_genres or raw_genres == _IMDB_NULL:
        return (), Genre.DRAMA
    genres = tuple(g.strip() for g in raw_genres.split(",") if g.strip() and g.strip() != _IMDB_NULL)
    lowered = {g.lower() for g in genres}
    for key, mapped in _GENRE_PRIORITY:
        if key in lowered:
            return genres, mapped
    return genres, Genre.DRAMA


def validate_input_path(path: Path, allowed_root: Path | None = None) -> Path:
    """Resolve and validate an external input path against an optional root."""
    resolved = path.resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Path {resolved} escapes allowed root {root_resolved}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"Input file not found: {resolved}")
    return resolved


def _stream_tsv_rows(path: Path, allowed_root: Path | None = None) -> Iterator[dict[str, str]]:
    """Stream TSV or gzipped TSV rows as dicts without loading the file into RAM."""
    resolved = validate_input_path(path, allowed_root=allowed_root)
    opener = gzip.open if resolved.suffix == ".gz" else open
    with opener(resolved, mode="rt", encoding="utf-8", errors="replace", newline="") as handle:
        header_line = handle.readline(_MAX_LINE_BYTES)
        if not header_line:
            return
        headers = header_line.rstrip("\r\n").split("\t")
        num_cols = len(headers)
        for line in handle:
            if len(line) >= _MAX_LINE_BYTES:
                raise ValueError(f"TSV line exceeds {_MAX_LINE_BYTES} character limit in {resolved}")
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < num_cols:
                fields.extend([_IMDB_NULL] * (num_cols - len(fields)))
            yield dict(zip(headers, fields[:num_cols]))


def _parse_int(value: str | None) -> int | None:
    if not value or value == _IMDB_NULL:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if not value or value == _IMDB_NULL:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _parse_characters_field(raw: str | None) -> tuple[str, ...]:
    if not raw or raw == _IMDB_NULL:
        return ()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return tuple(str(item).strip() for item in parsed if str(item).strip())
    except json.JSONDecodeError:
        pass
    cleaned = raw.strip("[]\"' ")
    return (cleaned,) if cleaned else ()


@dataclass(frozen=True)
class ImdbCastMember:
    """Canonical cast/principal entry from IMDb title.principals.tsv."""

    imdb_person_id: str
    billing_rank: int
    category: str
    characters: tuple[str, ...] = ()


@dataclass
class ImdbTitleRecord:
    """Aggregated IMDb metadata and ranked cast for a single title."""

    imdb_title_id: str
    title: str
    normalized_title: str
    year: int | None
    runtime_minutes: int | None
    genres: tuple[str, ...]
    primary_genre: Genre
    rating: float = 7.0
    num_votes: int = 0
    cast: list[ImdbCastMember] = field(default_factory=list)


class ImdbEntityIndex:
    """In-memory index of filtered IMDb titles and ranked cast members."""

    def __init__(self) -> None:
        self.titles_by_id: dict[str, ImdbTitleRecord] = {}
        self.title_ids_by_normalized_name: dict[str, list[str]] = {}

    def add_title(self, record: ImdbTitleRecord) -> None:
        self.titles_by_id[record.imdb_title_id] = record
        bucket = self.title_ids_by_normalized_name.setdefault(record.normalized_title, [])
        if record.imdb_title_id not in bucket:
            bucket.append(record.imdb_title_id)

    def remove_title(self, imdb_title_id: str) -> None:
        record = self.titles_by_id.pop(imdb_title_id, None)
        if record is None:
            return
        bucket = self.title_ids_by_normalized_name.get(record.normalized_title)
        if bucket and imdb_title_id in bucket:
            bucket.remove(imdb_title_id)
            if not bucket:
                self.title_ids_by_normalized_name.pop(record.normalized_title, None)

    def get_by_id(self, imdb_title_id: str) -> ImdbTitleRecord | None:
        return self.titles_by_id.get(imdb_title_id)

    def lookup_by_title(self, title: str, year: int | None = None) -> ImdbTitleRecord | None:
        norm = normalize_name(title)
        candidate_ids = self.title_ids_by_normalized_name.get(norm, [])
        if not candidate_ids:
            return None
        if year is not None:
            for tid in candidate_ids:
                rec = self.titles_by_id[tid]
                if rec.year == year:
                    return rec
        return max(
            (self.titles_by_id[tid] for tid in candidate_ids),
            key=lambda rec: (rec.num_votes, rec.rating),
        )

    def resolve_character(
        self,
        imdb_title_id: str,
        character_name: str,
    ) -> ImdbCastMember | None:
        """Match a screenplay character cue to a ranked IMDb cast member."""
        record = self.titles_by_id.get(imdb_title_id)
        if record is None or not record.cast:
            return None
        target_norm = normalize_name(character_name)
        if not target_norm:
            return None

        # Exact normalized character name match first
        for member in record.cast:
            for alias in member.characters:
                if normalize_name(alias) == target_norm:
                    return member

        # Token overlap fallback (e.g. "JOHN" matching "John McClane")
        target_tokens = set(target_norm.split())
        best_member: ImdbCastMember | None = None
        best_overlap = 0
        for member in record.cast:
            for alias in member.characters:
                alias_tokens = set(normalize_name(alias).split())
                overlap = len(target_tokens & alias_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_member = member
        return best_member


def load_imdb_entity_index(
    basics_path: Path,
    principals_path: Path | None = None,
    ratings_path: Path | None = None,
    *,
    min_votes: int = 0,
    target_title_ids: set[str] | None = None,
    title_types: tuple[str, ...] = ("movie",),
    allowed_root: Path | None = None,
    max_cast_per_title: int = 12,
) -> ImdbEntityIndex:
    """Stream IMDb TSV(.gz) tables into a filtered ImdbEntityIndex.

    Only titles matching `title_types` (and optional `target_title_ids` / `min_votes`)
    are retained, keeping memory bounded even on full IMDb exports.
    """
    index = ImdbEntityIndex()
    allowed_types = set(title_types)

    for row in _stream_tsv_rows(basics_path, allowed_root=allowed_root):
        tconst = row.get("tconst", "")
        if not tconst.startswith("tt"):
            continue
        if target_title_ids is not None and tconst not in target_title_ids:
            continue
        if row.get("titleType") not in allowed_types:
            continue
        if row.get("isAdult") == "1":
            continue

        title = row.get("primaryTitle") or row.get("originalTitle") or tconst
        if title == _IMDB_NULL:
            title = tconst
        genres, primary_genre = normalize_imdb_genres(row.get("genres"))
        index.add_title(
            ImdbTitleRecord(
                imdb_title_id=tconst,
                title=title,
                normalized_title=normalize_name(title),
                year=_parse_int(row.get("startYear")),
                runtime_minutes=_parse_int(row.get("runtimeMinutes")),
                genres=genres,
                primary_genre=primary_genre,
            )
        )

    if ratings_path is not None and index.titles_by_id:
        for row in _stream_tsv_rows(ratings_path, allowed_root=allowed_root):
            tconst = row.get("tconst", "")
            record = index.get_by_id(tconst)
            if record is None:
                continue
            record.rating = _parse_float(row.get("averageRating"), default=7.0)
            record.num_votes = _parse_int(row.get("numVotes")) or 0

        if min_votes > 0:
            to_prune = [
                tid for tid, rec in index.titles_by_id.items() if rec.num_votes < min_votes
            ]
            for tid in to_prune:
                index.remove_title(tid)

    if principals_path is not None and index.titles_by_id:
        allowed_categories = {"actor", "actress", "self"}
        for row in _stream_tsv_rows(principals_path, allowed_root=allowed_root):
            tconst = row.get("tconst", "")
            record = index.get_by_id(tconst)
            if record is None:
                continue
            nconst = row.get("nconst", "")
            if not nconst.startswith("nm"):
                continue
            category = row.get("category", "")
            if category not in allowed_categories:
                continue
            ordering = _parse_int(row.get("ordering")) or (len(record.cast) + 1)
            if ordering > max_cast_per_title:
                continue
            record.cast.append(
                ImdbCastMember(
                    imdb_person_id=nconst,
                    billing_rank=ordering,
                    category=category,
                    characters=_parse_characters_field(row.get("characters")),
                )
            )
        for record in index.titles_by_id.values():
            record.cast.sort(key=lambda member: member.billing_rank)

    return index
