"""CLI to ingest IMDb TSVs + MovieSum/STAGE screenplays into stratified JSONL graph splits (M2)."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
import gzip
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from cinema_narrative_gnn.imdb_loader import (
    ImdbEntityIndex,
    load_imdb_entity_index,
    validate_input_path,
)
from cinema_narrative_gnn.llm_extractor import (
    LLMScreenplayExtractor,
    save_corpus_jsonl,
)
from cinema_narrative_gnn.schema import FilmGraphSequence, Genre
from cinema_narrative_gnn.screenplay_parser import parse_screenplay_to_film_graph

logger = logging.getLogger(__name__)

IMDB_BASE_URL = "https://datasets.imdbws.com"
IMDB_FILES: tuple[str, ...] = (
    "title.basics.tsv.gz",
    "title.principals.tsv.gz",
    "title.ratings.tsv.gz",
)
DEFAULT_MOVIESUM_HF_REPO = "rohitsaxena/MovieSum"
DEFAULT_STAGE_HF_REPO = "allenai/stage"


def download_file(
    url: str,
    dest: Path,
    *,
    timeout: float = 120.0,
    headers: dict[str, str] | None = None,
) -> Path:
    """Stream-download a URL to ``dest`` atomically using stdlib urllib.request."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    req_headers = {"User-Agent": "cinema-narrative-gnn/0.1"}
    if headers:
        req_headers.update(headers)
    req = urllib_request.Request(url, headers=req_headers)
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp, part_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 256)
        part_path.replace(dest)
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise
    return dest


def download_imdb_tsvs(
    data_dir: Path,
    *,
    base_url: str = IMDB_BASE_URL,
    timeout: float = 120.0,
) -> dict[str, Path]:
    """Download missing IMDb public TSV.gz tables into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    base = base_url.rstrip("/")
    paths: dict[str, Path] = {}
    for filename in IMDB_FILES:
        dest = data_dir / filename
        if not dest.is_file():
            url = f"{base}/{filename}"
            logger.info("Downloading IMDb table %s -> %s", url, dest)
            download_file(url, dest, timeout=timeout)
        paths[filename] = dest
    return paths


HF_TOKEN_ENV = "HF_TOKEN"


def get_hf_token() -> str | None:
    """Return the optional HuggingFace token from the environment (never logged)."""
    token = os.environ.get(HF_TOKEN_ENV, "").strip()
    return token or None


def download_hf_dataset_jsonl(
    repo_id: str,
    dest_path: Path,
    *,
    timeout: float = 120.0,
    token: str | None = None,
) -> Path | None:
    """Download a HuggingFace screenplay dataset (MovieSum/STAGE) as JSONL.

    When ``token`` is given it is sent as ``Authorization: Bearer <token>`` (needed for
    gated repos such as ``allenai/stage``); it is never logged. On 401/403 a clean
    warning is logged and ``None`` is returned so callers can fall back.

    Tries the optional ``datasets`` library first, then falls back to downloading
    raw ``.json`` / ``.jsonl`` files directly from the HuggingFace Hub API via
    stdlib ``urllib.request``. Returns ``None`` if neither succeeds.
    """
    if dest_path.is_file():
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Path 1: optional HuggingFace `datasets` library
    try:
        import datasets as hf_datasets  # type: ignore[import-not-found]

        ds_dict = (
            hf_datasets.load_dataset(repo_id, token=token) if token else hf_datasets.load_dataset(repo_id)
        )
        part_path = dest_path.with_suffix(dest_path.suffix + ".part")
        with part_path.open("wt", encoding="utf-8", newline="\n") as handle:
            for split_name in ds_dict:
                for row in ds_dict[split_name]:
                    handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        part_path.replace(dest_path)
        logger.info("Exported HuggingFace dataset %s -> %s", repo_id, dest_path)
        return dest_path
    except ImportError:
        logger.info("Optional 'datasets' package not installed; trying HF Hub HTTP API for %s", repo_id)
    except Exception as exc:
        logger.warning("datasets.load_dataset(%s) failed (%s); trying HF Hub HTTP API", repo_id, exc)

    # Path 2: stdlib urllib.request against HF Hub dataset tree API
    tree_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main"
    auth_headers = {"Authorization": f"Bearer {token}"} if token else None
    req = urllib_request.Request(
        tree_url, headers={"User-Agent": "cinema-narrative-gnn/0.1", **(auth_headers or {})}
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            entries = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib_error.HTTPError as exc:
        if exc.code in (401, 403):
            if token:
                logger.warning(
                    "HuggingFace rejected HF_TOKEN for %s (HTTP %d); check token access to the gated "
                    "dataset. Skipping.",
                    repo_id,
                    exc.code,
                )
            else:
                logger.warning(
                    "HuggingFace dataset %s is gated (HTTP %d); set the HF_TOKEN env var to download "
                    "it. Skipping.",
                    repo_id,
                    exc.code,
                )
        else:
            logger.warning("Could not query HuggingFace Hub for %s: HTTP %d", repo_id, exc.code)
        return None
    except (urllib_error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not query HuggingFace Hub for %s: %s", repo_id, exc)
        return None

    if not isinstance(entries, list):
        return None

    json_files = [
        entry["path"]
        for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
        and entry["path"].lower().endswith((".jsonl", ".json"))
        and not entry["path"].lower().endswith("dataset_infos.json")
    ]
    if not json_files:
        logger.warning(
            "No raw JSON/JSONL files found in HF repo %s (install 'datasets' to read Parquet splits).",
            repo_id,
        )
        return None

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with part_path.open("wt", encoding="utf-8", newline="\n") as out:
            for rel_path in json_files:
                file_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
                tmp_file = dest_path.parent / f".hf_tmp_{Path(rel_path).name}"
                download_file(file_url, tmp_file, timeout=timeout, headers=auth_headers)
                try:
                    for record in iter_screenplay_records(tmp_file, allowed_root=dest_path.parent):
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                finally:
                    tmp_file.unlink(missing_ok=True)
        part_path.replace(dest_path)
    except Exception as exc:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        logger.warning("Failed downloading JSON files from HF repo %s: %s", repo_id, exc)
        return None

    return dest_path


def iter_screenplay_records(
    path: Path,
    *,
    allowed_root: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield screenplay record dicts from a JSON, JSONL, or .gz file."""
    resolved = validate_input_path(path, allowed_root=allowed_root)
    opener = gzip.open if resolved.suffix == ".gz" else open
    with opener(resolved, mode="rt", encoding="utf-8", errors="replace") as handle:
        # Peek first non-whitespace character to distinguish JSON array/object vs JSONL
        content_head = ""
        while True:
            ch = handle.read(1)
            if not ch:
                return
            if not ch.isspace():
                content_head = ch
                break

        rest = handle.read()
        full_text = content_head + rest

    if content_head == "[":
        loaded = json.loads(full_text)
        if isinstance(loaded, list):
            for item in loaded:
                if isinstance(item, dict):
                    yield item
        return

    # Single JSON object vs JSONL stream
    if "\n" not in full_text.strip():
        loaded = json.loads(full_text)
        if isinstance(loaded, dict):
            yield loaded
        return

    try:
        loaded = json.loads(full_text)
        if isinstance(loaded, dict):
            yield loaded
            return
    except json.JSONDecodeError:
        pass

    for line in full_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if isinstance(item, dict):
            yield item


_MOVIESUM_XML_TAG_RE = re.compile(
    r"<(stage_direction|scene_description|character|dialogue)>(.*?)</\1>",
    re.DOTALL,
)
_SCENE_HEADING_RE = re.compile(r"^(?:INT|EXT|INT\./EXT|EXT\./INT|I/E)[.\s]", re.IGNORECASE)


def _moviesum_xml_to_fountain(xml_text: str) -> str:
    """Convert MovieSum XML ``<script><scene>...`` markup into standard Fountain text."""
    scenes = xml_text.split("<scene>")
    out_scenes: list[str] = []
    for idx, sc in enumerate(scenes[1:], 1):
        sc = sc.split("</scene>", 1)[0]
        parts = _MOVIESUM_XML_TAG_RE.findall(sc)
        lines: list[str] = []
        has_heading = False
        for tag, content in parts:
            cleaned = " ".join(content.strip().split())
            if not cleaned:
                continue
            if tag == "stage_direction":
                if _SCENE_HEADING_RE.match(cleaned):
                    has_heading = True
                    lines.append(f"\n{cleaned.upper()}\n")
                else:
                    lines.append(cleaned)
            elif tag == "character":
                lines.append(f"\n{cleaned.upper()}")
            elif tag == "dialogue":
                lines.append(f"{cleaned}\n")
            elif tag == "scene_description":
                lines.append(f"{cleaned}\n")
        if not has_heading and lines:
            lines.insert(0, f"\nINT. SCENE {idx} - DAY\n")
        if lines:
            out_scenes.append("\n".join(lines))
    return "\n\n".join(out_scenes)


def _normalize_screenplay_record(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize MovieSum XML scripts and movie_name_YYYY titles before parsing."""
    raw_script = record.get("script")
    needs_xml = isinstance(raw_script, str) and "<scene>" in raw_script
    needs_title = not record.get("title") and isinstance(record.get("movie_name"), str)
    if not needs_xml and not needs_title:
        return record
    updated = dict(record)
    if needs_xml:
        updated["script"] = _moviesum_xml_to_fountain(raw_script)
    if needs_title:
        movie_name = str(record["movie_name"])
        updated["title"] = re.sub(r"_\d{4}$", "", movie_name).strip() or movie_name
    return updated


def _find_imdb_file(data_dir: Path, filename: str) -> Path | None:
    stem_plain = filename[:-3] if filename.endswith(".gz") else filename
    candidates = [
        data_dir / filename,
        data_dir / stem_plain,
        data_dir / "imdb" / filename,
        data_dir / "imdb" / stem_plain,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _discover_screenplay_files(
    data_dir: Path,
    explicit_path: Path | None,
    prefix: str,
) -> list[Path]:
    if explicit_path is not None:
        if explicit_path.is_dir():
            return sorted(
                p
                for p in explicit_path.iterdir()
                if p.is_file() and p.name.lower().endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz"))
            )
        return [explicit_path]

    found: list[Path] = []
    search_dirs = [data_dir, data_dir / prefix]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for candidate in sorted(directory.iterdir()):
            if not candidate.is_file():
                continue
            low = candidate.name.lower()
            if (
                (low.startswith(prefix) or directory.name.lower() == prefix)
                and low.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz"))
            ):
                found.append(candidate)
    return found


_ROMAN_RE = r"(?:ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)"
_SEQUEL_SUBTITLE_WORDS = frozenset(
    {"reloaded", "revolutions", "returns", "rises", "begins", "resurrections", "reborn", "forever"}
)
_SEQUEL_TAIL_RE = re.compile(rf"\s+(?:part\s+)?(?:\d{{1,2}}|{_ROMAN_RE})$")


def franchise_base_title(title: str) -> str:
    """Normalize a title to its franchise base (strip subtitles/sequel numerals)."""
    text = re.sub(r"\(\d{4}\)\s*$", "", title.lower()).strip()
    text = re.split(r"\s*[:\u2013\u2014]\s+|\s+-\s+", text, maxsplit=1)[0]
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = " ".join(text.split())
    for _ in range(3):
        stripped = _SEQUEL_TAIL_RE.sub("", text)
        words = stripped.split()
        if len(words) > 1 and words[-1] in _SEQUEL_SUBTITLE_WORDS:
            stripped = " ".join(words[:-1])
        if stripped == text or not stripped:
            break
        text = stripped
    return text


def _is_word_prefix(a: str, b: str) -> bool:
    if not a or not b:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return long_ == short or long_.startswith(short + " ")


def top_cast_ids(
    imdb_index: ImdbEntityIndex | None, imdb_title_id: str, *, top_n: int = 3
) -> frozenset[str]:
    """Return the top-billed ``nm*`` IDs for a title (empty when unknown)."""
    if imdb_index is None:
        return frozenset()
    record = imdb_index.titles_by_id.get(imdb_title_id)
    if record is None:
        return frozenset()
    ranked = sorted(record.cast, key=lambda m: m.billing_rank)[:top_n]
    return frozenset(m.imdb_person_id for m in ranked if m.imdb_person_id.startswith("nm"))


def group_franchise_clusters(
    films: Sequence[FilmGraphSequence],
    *,
    imdb_index: ImdbEntityIndex | None = None,
    min_shared_cast: int = 2,
) -> list[list[FilmGraphSequence]]:
    """Cluster films into franchises by base title and shared top-3 cast.

    Two films are linked when they share a normalized base title, or when they share at
    least ``min_shared_cast`` top-3 ``nm*`` cast IDs and are in the same genre or have
    prefix-related titles. Clusters are the connected components (deterministic order).
    """
    ordered = sorted(films, key=lambda f: f.imdb_title_id)
    parent = list(range(len(ordered)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    bases = [franchise_base_title(f.title) for f in ordered]
    casts = [top_cast_ids(imdb_index, f.imdb_title_id) for f in ordered]
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            if bases[i] and bases[i] == bases[j]:
                union(i, j)
            elif len(casts[i] & casts[j]) >= min_shared_cast and (
                ordered[i].genre == ordered[j].genre or _is_word_prefix(bases[i], bases[j])
            ):
                union(i, j)

    clusters: dict[int, list[FilmGraphSequence]] = {}
    for idx, film in enumerate(ordered):
        clusters.setdefault(find(idx), []).append(film)
    return [clusters[k] for k in sorted(clusters)]


def stratified_split_films(
    films: Sequence[FilmGraphSequence],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    imdb_index: ImdbEntityIndex | None = None,
) -> tuple[list[FilmGraphSequence], list[FilmGraphSequence], list[FilmGraphSequence]]:
    """Deterministically split films into (train, val, test), genre-stratified.

    Franchise clusters (see :func:`group_franchise_clusters`) are assigned atomically so
    sequels never leak across splits. A cluster is stratified under its majority genre.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if not (0.0 <= val_ratio < 1.0) or train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"val_ratio must be in [0, 1) with train_ratio + val_ratio < 1.0, "
            f"got train={train_ratio}, val={val_ratio}"
        )

    rng = random.Random(seed)
    clusters = group_franchise_clusters(films, imdb_index=imdb_index)
    genre_order = list(Genre)
    by_genre: dict[Genre, list[list[FilmGraphSequence]]] = {genre: [] for genre in Genre}
    for cluster in clusters:
        counts = Counter(f.genre for f in cluster)
        primary = max(genre_order, key=lambda g: (counts.get(g, 0), -genre_order.index(g)))
        by_genre[primary].append(cluster)

    train: list[FilmGraphSequence] = []
    val: list[FilmGraphSequence] = []
    test: list[FilmGraphSequence] = []
    outputs = (train, val, test)

    for genre in Genre:
        bucket = by_genre[genre]
        if not bucket:
            continue
        rng.shuffle(bucket)
        n = sum(len(c) for c in bucket)
        if n <= 2:
            n_val, n_test = 0, 0
        else:
            n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
            n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
            if n - n_val - n_test < 1:
                remaining = n - 1
                n_val = max(1, remaining // 2) if val_ratio > 0 and remaining >= 2 else 0
                n_test = n - 1 - n_val
        targets = [n - n_val - n_test, n_val, n_test]
        filled = [0, 0, 0]
        # Largest clusters first so big franchises land before singletons fill the gaps.
        for cluster in sorted(bucket, key=lambda c: -len(c)):
            deficits = [targets[k] - filled[k] for k in range(3)]
            k = max(range(3), key=lambda i: (deficits[i], -i))
            outputs[k].extend(cluster)
            filled[k] += len(cluster)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _genre_counts(films: Sequence[FilmGraphSequence]) -> dict[str, int]:
    counts = Counter(film.genre.value for film in films)
    return {genre.value: counts.get(genre.value, 0) for genre in Genre if counts.get(genre.value, 0) > 0}


def prepare_corpus(
    *,
    data_dir: Path,
    out_dir: Path,
    download: bool = False,
    imdb_base_url: str = IMDB_BASE_URL,
    moviesum_path: Path | None = None,
    stage_path: Path | None = None,
    hf_moviesum_repo: str = DEFAULT_MOVIESUM_HF_REPO,
    hf_stage_repo: str = DEFAULT_STAGE_HF_REPO,
    min_votes: int = 100,
    min_scenes: int = 2,
    limit: int | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    llm_base_url: str | None = None,
    llm_model: str = "Qwen/Qwen2.5-14B-Instruct",
    llm_api_key: str = "EMPTY",
    llm_timeout: float = 30.0,
    llm_max_retries: int = 2,
) -> dict[str, Any]:
    """Run the full IMDb + MovieSum/STAGE ingestion and stratified JSONL export pipeline."""
    data_dir = data_dir.resolve()
    out_dir = out_dir.resolve()

    if download:
        download_imdb_tsvs(data_dir, base_url=imdb_base_url)
        if moviesum_path is None:
            download_hf_dataset_jsonl(hf_moviesum_repo, data_dir / "moviesum.jsonl")
        if stage_path is None:
            download_hf_dataset_jsonl(
                hf_stage_repo, data_dir / "stage.jsonl", token=get_hf_token()
            )

    # 1. Load IMDb entity index if tables are present
    imdb_index: ImdbEntityIndex | None = None
    basics_path = _find_imdb_file(data_dir, "title.basics.tsv.gz")
    principals_path = _find_imdb_file(data_dir, "title.principals.tsv.gz")
    ratings_path = _find_imdb_file(data_dir, "title.ratings.tsv.gz")
    if basics_path is not None:
        logger.info("Loading IMDb entity index from %s (min_votes=%d)", basics_path, min_votes)
        imdb_index = load_imdb_entity_index(
            basics_path,
            principals_path=principals_path,
            ratings_path=ratings_path,
            min_votes=min_votes,
            allowed_root=data_dir,
        )
        logger.info("Indexed %d IMDb feature films", len(imdb_index.titles_by_id))
    else:
        logger.warning("No IMDb title.basics.tsv(.gz) found in %s; proceeding without IMDb alignment", data_dir)

    # 2. Discover screenplay files
    screenplay_files: list[Path] = []
    screenplay_files.extend(_discover_screenplay_files(data_dir, moviesum_path, "moviesum"))
    screenplay_files.extend(_discover_screenplay_files(data_dir, stage_path, "stage"))
    # Deduplicate while preserving order
    seen_paths: set[Path] = set()
    unique_files: list[Path] = []
    for path in screenplay_files:
        resolved = path.resolve()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            unique_files.append(resolved)

    extractor: LLMScreenplayExtractor | None = None
    if llm_base_url:
        extractor = LLMScreenplayExtractor(
            base_url=llm_base_url,
            model=llm_model,
            api_key=llm_api_key,
            timeout_seconds=llm_timeout,
            max_retries=llm_max_retries,
            fallback_to_heuristics=True,
        )

    # 3. Parse and align screenplays, deduplicating by imdb_title_id
    films_by_id: dict[str, FilmGraphSequence] = {}
    records_seen = 0
    for sp_file in unique_files:
        allowed_root = data_dir if str(sp_file).startswith(str(data_dir)) else sp_file.parent
        for record in iter_screenplay_records(sp_file, allowed_root=allowed_root):
            records_seen += 1
            record = _normalize_screenplay_record(record)
            if extractor is not None:
                film = extractor.extract_film(record, imdb_index=imdb_index)
            else:
                film = parse_screenplay_to_film_graph(record, imdb_index=imdb_index)

            if film.num_scenes < min_scenes:
                continue

            existing = films_by_id.get(film.imdb_title_id)
            if existing is None or film.num_scenes > existing.num_scenes:
                films_by_id[film.imdb_title_id] = film

            if limit is not None and len(films_by_id) >= limit:
                break
        if limit is not None and len(films_by_id) >= limit:
            break

    all_films = list(films_by_id.values())
    train_films, val_films, test_films = stratified_split_films(
        all_films,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
        imdb_index=imdb_index,
    )
    franchise_clusters = group_franchise_clusters(all_films, imdb_index=imdb_index)
    split_of = {
        f.imdb_title_id: name
        for name, fs in (("train", train_films), ("val", val_films), ("test", test_films))
        for f in fs
    }
    zero_leakage = all(
        len({split_of[f.imdb_title_id] for f in c}) == 1 for c in franchise_clusters
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_corpus_jsonl(train_films, out_dir / "train.jsonl")
    save_corpus_jsonl(val_films, out_dir / "val.jsonl")
    save_corpus_jsonl(test_films, out_dir / "test.jsonl")

    manifest: dict[str, Any] = {
        "records_seen": records_seen,
        "total_films": len(all_films),
        "imdb_indexed_titles": len(imdb_index.titles_by_id) if imdb_index is not None else 0,
        "extraction_mode": "llm" if extractor is not None else "heuristic",
        "splits": {
            "train": {"count": len(train_films), "genres": _genre_counts(train_films)},
            "val": {"count": len(val_films), "genres": _genre_counts(val_films)},
            "test": {"count": len(test_films), "genres": _genre_counts(test_films)},
        },
        "seed": seed,
        "franchise_clusters": len(franchise_clusters),
        "zero_franchise_leakage": zero_leakage,
    }
    if extractor is not None:
        manifest["llm_stats"] = dict(extractor.stats)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest IMDb public TSVs and MovieSum/STAGE screenplays into stratified "
            "train/val/test JSONL FilmGraphSequence splits."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing (or receiving) IMDb TSVs and screenplay datasets.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/real_corpus"),
        help="Output directory for train.jsonl, val.jsonl, test.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing IMDb TSVs from datasets.imdbws.com and HF screenplay datasets.",
    )
    parser.add_argument(
        "--imdb-base-url",
        type=str,
        default=IMDB_BASE_URL,
        help="Base URL for IMDb public TSV.gz downloads.",
    )
    parser.add_argument(
        "--moviesum-path",
        type=Path,
        default=None,
        help="Optional explicit path to MovieSum JSON/JSONL file or directory.",
    )
    parser.add_argument(
        "--stage-path",
        type=Path,
        default=None,
        help="Optional explicit path to STAGE JSONL file or directory.",
    )
    parser.add_argument(
        "--hf-moviesum-repo",
        type=str,
        default=DEFAULT_MOVIESUM_HF_REPO,
        help="HuggingFace dataset repo ID for MovieSum when --download is set.",
    )
    parser.add_argument(
        "--hf-stage-repo",
        type=str,
        default=DEFAULT_STAGE_HF_REPO,
        help="HuggingFace dataset repo ID for STAGE when --download is set.",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=100,
        help="Minimum IMDb vote count for indexing feature films.",
    )
    parser.add_argument(
        "--min-scenes",
        type=int,
        default=2,
        help="Minimum parsed scenes required to keep a film.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total aligned films to emit.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of each genre allocated to train.jsonl.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction of each genre allocated to val.jsonl.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified splitting.",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base URL (e.g. http://localhost:8000/v1) for LLM extraction.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="Qwen/Qwen2.5-14B-Instruct",
        help="Model name to request from the OpenAI-compatible LLM endpoint.",
    )
    parser.add_argument(
        "--llm-api-key",
        type=str,
        default="EMPTY",
        help="Bearer API key for the OpenAI-compatible LLM endpoint.",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=30.0,
        help="Per-request HTTP timeout in seconds for LLM extraction.",
    )
    parser.add_argument(
        "--llm-max-retries",
        type=int,
        default=2,
        help="Maximum schema/parse retries per scene for LLM extraction.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    manifest = prepare_corpus(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        download=args.download,
        imdb_base_url=args.imdb_base_url,
        moviesum_path=args.moviesum_path,
        stage_path=args.stage_path,
        hf_moviesum_repo=args.hf_moviesum_repo,
        hf_stage_repo=args.hf_stage_repo,
        min_votes=args.min_votes,
        min_scenes=args.min_scenes,
        limit=args.limit,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        llm_timeout=args.llm_timeout,
        llm_max_retries=args.llm_max_retries,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
