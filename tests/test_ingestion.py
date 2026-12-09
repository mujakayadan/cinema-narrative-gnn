"""Unit tests for M2 IMDb TSV streaming loader (T-002) and screenplay parser (T-003)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from cinema_narrative_gnn import (
    EdgeType,
    Genre,
    NarrativeTGN,
    compile_video_conditioning_plan,
    extract_temporal_motifs,
    load_imdb_entity_index,
    load_moviesum_json,
    load_stage_jsonl,
    normalize_imdb_genres,
    parse_screenplay_to_film_graph,
)


def _write_gz_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    lines = ["\t".join(header)]
    lines.extend("\t".join(row) for row in rows)
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(lines) + "\n")


def _build_imdb_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    basics = tmp_path / "title.basics.tsv.gz"
    ratings = tmp_path / "title.ratings.tsv.gz"
    principals = tmp_path / "title.principals.tsv.gz"

    _write_gz_tsv(
        basics,
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear", "runtimeMinutes", "genres"],
        [
            ["tt0133093", "movie", "The Matrix", "The Matrix", "0", "1999", r"\N", "136", "Action,Sci-Fi"],
            ["tt0000001", "short", "Carmencita", "Carmencita", "0", "1894", r"\N", "1", "Documentary"],
            ["tt9999999", "movie", "Low Vote Indie", "Low Vote Indie", "0", "2020", r"\N", "90", "Crime,Drama"],
        ],
    )
    _write_gz_tsv(
        ratings,
        ["tconst", "averageRating", "numVotes"],
        [
            ["tt0133093", "8.7", "2100000"],
            ["tt0000001", "5.7", "2000"],
            ["tt9999999", "6.1", "25"],
        ],
    )
    _write_gz_tsv(
        principals,
        ["tconst", "ordering", "nconst", "category", "job", "characters"],
        [
            ["tt0133093", "1", "nm0000206", "actor", r"\N", '["Neo"]'],
            ["tt0133093", "2", "nm0000401", "actor", r"\N", '["Morpheus"]'],
            ["tt0133093", "3", "nm0005251", "actress", r"\N", '["Trinity"]'],
            ["tt0133093", "4", "nm0905152", "director", r"\N", r"\N"],
        ],
    )
    return basics, principals, ratings


def test_imdb_streaming_loader_and_genre_normalization(tmp_path: Path) -> None:
    basics, principals, ratings = _build_imdb_fixtures(tmp_path)
    index = load_imdb_entity_index(
        basics,
        principals_path=principals,
        ratings_path=ratings,
        min_votes=100,
        allowed_root=tmp_path,
    )

    assert set(index.titles_by_id.keys()) == {"tt0133093"}
    matrix = index.get_by_id("tt0133093")
    assert matrix is not None
    assert matrix.primary_genre == Genre.SCIFI
    assert matrix.rating == pytest.approx(8.7)
    assert [m.imdb_person_id for m in matrix.cast] == ["nm0000206", "nm0000401", "nm0005251"]

    neo = index.resolve_character("tt0133093", "NEO")
    assert neo is not None
    assert neo.billing_rank == 1

    _, mapped_crime = normalize_imdb_genres("Crime,Drama")
    assert mapped_crime == Genre.HEIST


def test_imdb_loader_rejects_path_traversal(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.tsv.gz"
    _write_gz_tsv(outside, ["tconst"], [["tt0000002"]])

    with pytest.raises(ValueError, match="escapes allowed root"):
        load_imdb_entity_index(outside, allowed_root=allowed)


def test_moviesum_raw_screenplay_alignment_and_conditioning(tmp_path: Path) -> None:
    basics, principals, ratings = _build_imdb_fixtures(tmp_path)
    index = load_imdb_entity_index(basics, principals, ratings, allowed_root=tmp_path)

    moviesum_file = tmp_path / "moviesum.json"
    moviesum_payload = [
        {
            "movie_name": "The Matrix",
            "script": (
                "INT. HEART O' THE CITY HOTEL - NIGHT\n"
                "TRINITY\n"
                "Help me, Neo. We must trust Morpheus together.\n"
                "NEO\n"
                "I promise to protect you.\n"
                "\n"
                "INT. CONSTRUCT - DAY\n"
                "MORPHEUS\n"
                "Listen and learn, Neo. Remember your training.\n"
                "NEO\n"
                "Thank you, Morpheus.\n"
                "\n"
                "INT. SUBWAY STATION - NIGHT\n"
                "NEO\n"
                "You lied and tried to betray us! Fight me!\n"
                "TRINITY\n"
                "Save yourself, Neo!\n"
            ),
        }
    ]
    moviesum_file.write_text(json.dumps(moviesum_payload), encoding="utf-8")

    films = load_moviesum_json(moviesum_file, imdb_index=index, allowed_root=tmp_path)
    assert len(films) == 1
    film = films[0]
    assert film.imdb_title_id == "tt0133093"
    assert film.genre == Genre.SCIFI
    assert film.num_scenes == 3
    assert film.scenes[0].narrative_time == pytest.approx(0.0)
    assert film.scenes[0].act == 1
    assert film.scenes[1].narrative_time == pytest.approx(0.5)
    assert film.scenes[1].act == 2
    assert film.scenes[2].narrative_time == pytest.approx(1.0)
    assert film.scenes[2].act == 3

    # Verify IMDb nm* IDs and billing ranks carried through
    first_scene_ids = {n.imdb_person_id for n in film.scenes[0].nodes}
    assert {"nm0000206", "nm0005251"}.issubset(first_scene_ids)
    assert film.scenes[0].edges[0].sign == 1
    assert film.scenes[2].edges[0].sign == -1
    assert film.scenes[2].edges[0].edge_type == EdgeType.DECEPTION

    # Verify downstream compatibility with motif miner and video conditioning compiler
    motifs = extract_temporal_motifs(film)
    assert isinstance(motifs, dict)
    model = NarrativeTGN(seed=7)
    plan = compile_video_conditioning_plan(film, model)
    assert len(plan.frames) == 3


def test_stage_jsonl_parser(tmp_path: Path) -> None:
    stage_file = tmp_path / "stage.jsonl"
    record = {
        "title": "Synthetic Heist",
        "genre": "Crime,Thriller",
        "scenes": [
            {
                "heading": "INT. WAREHOUSE - NIGHT",
                "utterances": [
                    {"speaker": "ALEX", "text": "We agree to work together as a team."},
                    {"speaker": "BLAKE", "text": "I support the plan."},
                ],
            },
            {
                "heading": "EXT. ROOFTOP - NIGHT",
                "utterances": [
                    {"speaker": "ALEX", "text": "You betray me and steal the case!"},
                    {"speaker": "BLAKE", "text": "Never trust a rival."},
                ],
            },
        ],
    }
    stage_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

    films = load_stage_jsonl(stage_file, allowed_root=tmp_path)
    assert len(films) == 1
    film = films[0]
    assert film.genre == Genre.HEIST
    assert film.num_scenes == 2
    assert film.scenes[0].edges[0].sign == 1
    assert film.scenes[1].edges[0].sign == -1

    # Also verify direct dict parsing entry point
    direct = parse_screenplay_to_film_graph(record)
    assert direct.num_scenes == 2
