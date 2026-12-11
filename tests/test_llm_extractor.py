"""Unit tests for M2 JSONL serialization, LLMScreenplayExtractor, and prepare_real_corpus CLI."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
from pathlib import Path
from typing import Any
from urllib import error as urllib_error

import pytest

from cinema_narrative_gnn.imdb_loader import load_imdb_entity_index
from cinema_narrative_gnn.llm_extractor import (
    LLMExtractionError,
    LLMScreenplayExtractor,
    load_corpus_jsonl,
    save_corpus_jsonl,
)
from cinema_narrative_gnn.schema import (
    CharacterNode,
    EdgeType,
    FilmGraphSequence,
    Genre,
    RelationshipEdge,
    SceneGraph,
)
from cinema_narrative_gnn.screenplay_parser import parse_screenplay_to_film_graph


def _load_prepare_script_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_real_corpus.py"
    spec = importlib.util.spec_from_file_location("prepare_real_corpus", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_gz_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    lines = ["\t".join(header)]
    lines.extend("\t".join(row) for row in rows)
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(lines) + "\n")


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, payload: dict[str, Any] | str, status: int = 200) -> None:
        self.status = status
        raw = json.dumps(payload) if isinstance(payload, dict) else payload
        self._buf = io.BytesIO(raw.encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _openai_envelope(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _sample_film() -> FilmGraphSequence:
    return FilmGraphSequence(
        imdb_title_id="tt0133093",
        title="The Matrix",
        genre=Genre.SCIFI,
        rating=8.7,
        scenes=[
            SceneGraph(
                scene_index=0,
                narrative_time=0.0,
                act=1,
                nodes=[
                    CharacterNode(
                        character_id="nm0000206",
                        name="Neo",
                        archetype="protagonist",
                        billing_rank=1,
                        valence=0.35,
                        agency=0.72,
                        presence=1.0,
                        imdb_person_id="nm0000206",
                        static_traits=(0.12, -0.34, 0.56, -0.78),
                    ),
                    CharacterNode(
                        character_id="c1",
                        name="Agent Smith",
                        archetype="antagonist",
                        billing_rank=4,
                        valence=-0.85,
                        agency=0.91,
                        presence=0.8,
                        imdb_person_id=None,
                        static_traits=(-0.5, 0.25, -0.1, 0.9),
                    ),
                ],
                edges=[
                    RelationshipEdge(
                        source_id="nm0000206",
                        target_id="c1",
                        edge_type=EdgeType.RIVAL,
                        sign=-1,
                        intensity=0.88,
                        power_asymmetry=-0.19,
                    )
                ],
                scene_tension=0.77,
            ),
            SceneGraph(
                scene_index=1,
                narrative_time=1.0,
                act=3,
                nodes=[
                    CharacterNode(
                        character_id="nm0000206",
                        name="Neo",
                        archetype="protagonist",
                        billing_rank=1,
                        valence=0.8,
                        agency=0.95,
                        presence=1.0,
                        imdb_person_id="nm0000206",
                        static_traits=(0.12, -0.34, 0.56, -0.78),
                    )
                ],
                edges=[],
                scene_tension=0.92,
            ),
        ],
    )


def _sample_script_payload() -> dict[str, Any]:
    return {
        "movie_name": "The Matrix",
        "script": (
            "INT. INTERROGATION ROOM - NIGHT\n"
            "MR. ANDERSON\n"
            "I don't know what you want from me.\n"
            "TRINITY\n"
            "Trust me, Neo. Help is on the way.\n"
            "\n"
            "INT. SUBWAY STATION - NIGHT\n"
            "NEO\n"
            "You lied and tried to betray us!\n"
            "SMITH\n"
            "I hate this place. Fight me!\n"
        ),
    }


def _build_small_imdb_index(tmp_path: Path) -> Any:
    basics = tmp_path / "title.basics.tsv.gz"
    ratings = tmp_path / "title.ratings.tsv.gz"
    principals = tmp_path / "title.principals.tsv.gz"
    _write_gz_tsv(
        basics,
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear", "runtimeMinutes", "genres"],
        [["tt0133093", "movie", "The Matrix", "The Matrix", "0", "1999", r"\N", "136", "Action,Sci-Fi"]],
    )
    _write_gz_tsv(
        ratings,
        ["tconst", "averageRating", "numVotes"],
        [["tt0133093", "8.7", "2100000"]],
    )
    _write_gz_tsv(
        principals,
        ["tconst", "ordering", "nconst", "category", "job", "characters"],
        [
            ["tt0133093", "1", "nm0000206", "actor", r"\N", '["Neo"]'],
            ["tt0133093", "2", "nm0005251", "actress", r"\N", '["Trinity"]'],
            ["tt0133093", "3", "nm0915989", "actor", r"\N", '["Agent Smith"]'],
        ],
    )
    return load_imdb_entity_index(basics, principals, ratings, allowed_root=tmp_path)


# ---------------------------------------------------------------------------
# 1. JSONL round-trip tests
# ---------------------------------------------------------------------------


def test_jsonl_round_trip_preserves_all_fields(tmp_path: Path) -> None:
    film = _sample_film()
    plain_path = tmp_path / "corpus.jsonl"
    gz_path = tmp_path / "corpus.jsonl.gz"

    save_corpus_jsonl([film], plain_path)
    save_corpus_jsonl([film, film], gz_path)

    loaded_plain = load_corpus_jsonl(plain_path, allowed_root=tmp_path)
    assert loaded_plain == [film]
    assert isinstance(loaded_plain[0].scenes[0].nodes[0].static_traits, tuple)
    assert loaded_plain[0].scenes[0].nodes[1].imdb_person_id is None
    assert loaded_plain[0].scenes[0].edges[0].edge_type is EdgeType.RIVAL
    assert loaded_plain[0].scenes[0].edges[0].power_asymmetry == pytest.approx(-0.19)

    loaded_gz = load_corpus_jsonl(gz_path, limit=1, allowed_root=tmp_path)
    assert loaded_gz == [film]


def test_jsonl_loader_path_traversal_and_malformed_json(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.jsonl"
    save_corpus_jsonl([_sample_film()], outside)

    with pytest.raises(ValueError, match="escapes allowed root"):
        load_corpus_jsonl(outside, allowed_root=allowed)

    bad_file = allowed / "bad.jsonl"
    bad_file.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_corpus_jsonl(bad_file, allowed_root=allowed)


# ---------------------------------------------------------------------------
# 2. Mocked LLM extraction, alias merging, retry, and fallback tests
# ---------------------------------------------------------------------------


def test_llm_extractor_mocked_extraction_and_coreference_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imdb_index = _build_small_imdb_index(tmp_path)
    captured_requests: list[dict[str, Any]] = []

    scene_responses = [
        json.dumps(
            {
                "aliases": {"MR. ANDERSON": "NEO"},
                "scene_tension": 0.65,
                "characters": [
                    {
                        "name": "NEO",
                        "aliases": ["MR. ANDERSON", "THOMAS ANDERSON"],
                        "valence": -0.2,
                        "agency": 0.6,
                        "presence": 1.0,
                    },
                    {
                        "name": "TRINITY",
                        "aliases": [],
                        "valence": 0.75,
                        "agency": 0.85,
                        "presence": 1.0,
                    },
                ],
                "relationships": [
                    {
                        "source": "MR. ANDERSON",
                        "target": "TRINITY",
                        "edge_type": "ally",
                        "sign": 1,
                        "intensity": 0.9,
                        "power_asymmetry": -0.25,
                    }
                ],
            }
        ),
        json.dumps(
            {
                "aliases": {"SMITH": "AGENT SMITH"},
                "scene_tension": 0.95,
                "characters": [
                    {"name": "NEO", "valence": 0.1, "agency": 0.9, "presence": 1.0},
                    {"name": "AGENT SMITH", "valence": -0.95, "agency": 0.88, "presence": 1.0},
                ],
                "relationships": [
                    {
                        "source": "NEO",
                        "target": "SMITH",
                        "edge_type": "rival",
                        "sign": -1,
                        "intensity": 0.92,
                        "power_asymmetry": 0.15,
                    }
                ],
            }
        ),
    ]
    call_idx = {"n": 0}

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        captured_requests.append(
            {
                "url": req.full_url,
                "auth": req.get_header("Authorization"),
                "body": json.loads(req.data.decode("utf-8")),
                "timeout": timeout,
            }
        )
        idx = call_idx["n"]
        call_idx["n"] += 1
        return _FakeHTTPResponse(_openai_envelope(scene_responses[idx]))

    monkeypatch.setattr("cinema_narrative_gnn.llm_extractor.urllib_request.urlopen", fake_urlopen)

    extractor = LLMScreenplayExtractor(
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-14B-Instruct",
        api_key="test-token",
    )
    film = extractor.extract_film(_sample_script_payload(), imdb_index=imdb_index)

    assert len(captured_requests) == 2
    assert captured_requests[0]["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured_requests[0]["auth"] == "Bearer test-token"
    assert captured_requests[0]["body"]["model"] == "Qwen/Qwen2.5-14B-Instruct"

    assert extractor.stats["scenes_llm_ok"] == 2
    assert extractor.stats["scenes_fallback"] == 0
    assert film.imdb_title_id == "tt0133093"
    assert film.num_scenes == 2

    # Scene 0: MR. ANDERSON merged into NEO (nm0000206) and linked to TRINITY (nm0005251)
    s0 = film.scenes[0]
    assert s0.scene_tension == pytest.approx(0.65)
    assert {n.imdb_person_id for n in s0.nodes} == {"nm0000206", "nm0005251"}
    neo_node = next(n for n in s0.nodes if n.imdb_person_id == "nm0000206")
    assert neo_node.valence == pytest.approx(-0.2)
    assert neo_node.agency == pytest.approx(0.6)
    assert len(s0.edges) == 1
    assert s0.edges[0].source_id == "nm0000206"
    assert s0.edges[0].target_id == "nm0005251"
    assert s0.edges[0].edge_type == EdgeType.ALLY
    assert s0.edges[0].sign == 1
    assert s0.edges[0].intensity == pytest.approx(0.9)
    assert s0.edges[0].power_asymmetry == pytest.approx(-0.25)

    # Scene 1: SMITH merged into AGENT SMITH (nm0915989)
    s1 = film.scenes[1]
    assert len(s1.edges) == 1
    assert s1.edges[0].source_id == "nm0000206"
    assert s1.edges[0].target_id == "nm0915989"
    assert s1.edges[0].edge_type == EdgeType.RIVAL
    assert s1.edges[0].sign == -1
    assert s1.edges[0].power_asymmetry == pytest.approx(0.15)


def test_llm_extractor_retries_then_recovers_and_falls_back_on_malformed_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Scene 0: malformed JSON once, then valid fenced JSON on retry
    # Scene 1: invalid schema (sign=0) across all attempts -> falls back to heuristics
    responses = [
        "NOT VALID JSON {{{",
        '```json\n{"characters":[{"name":"NEO","valence":0.4,"agency":0.7}],'
        '"relationships":[]}\n```',
        json.dumps(
            {
                "characters": [{"name": "NEO", "valence": 0.1, "agency": 0.5}],
                "relationships": [
                    {
                        "source": "NEO",
                        "target": "SMITH",
                        "edge_type": "rival",
                        "sign": 0,  # invalid: must be -1 or 1
                        "intensity": 0.8,
                        "power_asymmetry": 0.0,
                    }
                ],
            }
        ),
        json.dumps({"wrong_key": []}),
    ]
    idx = {"n": 0}

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        content = responses[min(idx["n"], len(responses) - 1)]
        idx["n"] += 1
        return _FakeHTTPResponse(_openai_envelope(content))

    monkeypatch.setattr("cinema_narrative_gnn.llm_extractor.urllib_request.urlopen", fake_urlopen)

    extractor = LLMScreenplayExtractor(
        base_url="http://127.0.0.1:8000/v1",
        max_retries=1,
        fallback_to_heuristics=True,
    )
    heuristic_baseline = parse_screenplay_to_film_graph(_sample_script_payload())
    film = extractor.extract_film(_sample_script_payload())

    assert extractor.stats["scenes_llm_ok"] == 1
    assert extractor.stats["scenes_fallback"] == 1
    assert extractor.stats["retries_used"] == 2
    assert film.scenes[0].nodes[0].valence == pytest.approx(0.4)
    # Scene 1 fell back identically to screenplay_parser heuristics
    assert film.scenes[1] == heuristic_baseline.scenes[1]

    # Strict mode raises LLMExtractionError when fallback_to_heuristics=False
    idx["n"] = 2
    strict_extractor = LLMScreenplayExtractor(
        base_url="http://127.0.0.1:8000/v1",
        max_retries=1,
        fallback_to_heuristics=False,
    )
    with pytest.raises(LLMExtractionError):
        strict_extractor.extract_film(_sample_script_payload())


def test_llm_extractor_automatic_fallback_when_server_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_urlopen(req: Any, timeout: float = 30.0) -> Any:
        raise urllib_error.URLError("Connection refused")

    monkeypatch.setattr("cinema_narrative_gnn.llm_extractor.urllib_request.urlopen", failing_urlopen)

    extractor = LLMScreenplayExtractor(base_url="http://127.0.0.1:19999/v1", max_retries=2)
    assert extractor.is_available() is False

    baseline = parse_screenplay_to_film_graph(_sample_script_payload())
    result = extractor.extract_film(_sample_script_payload())

    assert result == baseline
    assert extractor.stats["scenes_llm_ok"] == 0
    assert extractor.stats["scenes_fallback"] == 2


# ---------------------------------------------------------------------------
# 3. prepare_real_corpus.py CLI tests on synthetic fixtures
# ---------------------------------------------------------------------------


def _build_synthetic_raw_dir(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 12 movies across 3 genres (4 Sci-Fi, 4 Thriller, 4 Heist)
    specs = [
        ("tt1000001", "Star Vault", "Sci-Fi"),
        ("tt1000002", "Nebula Drift", "Sci-Fi"),
        ("tt1000003", "Orbit Siege", "Sci-Fi"),
        ("tt1000004", "Quantum Dawn", "Sci-Fi"),
        ("tt2000001", "Night Chase", "Thriller"),
        ("tt2000002", "Shadow Pursuit", "Thriller"),
        ("tt2000003", "Cold Alibi", "Thriller"),
        ("tt2000004", "Silent Witness", "Thriller"),
        ("tt3000001", "Gold Job", "Crime,Drama"),
        ("tt3000002", "Bank Whisper", "Crime,Drama"),
        ("tt3000003", "Velvet Safe", "Crime,Drama"),
        ("tt3000004", "Marble Caper", "Crime,Drama"),
    ]

    _write_gz_tsv(
        raw_dir / "title.basics.tsv.gz",
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear", "runtimeMinutes", "genres"],
        [[tid, "movie", title, title, "0", "2020", r"\N", "110", genres] for tid, title, genres in specs],
    )
    _write_gz_tsv(
        raw_dir / "title.ratings.tsv.gz",
        ["tconst", "averageRating", "numVotes"],
        [[tid, "7.8", "5000"] for tid, _, _ in specs],
    )
    principals_rows = []
    for idx, (tid, _, _) in enumerate(specs, start=1):
        principals_rows.append([tid, "1", f"nm{idx:07d}", "actor", r"\N", '["Alex"]'])
        principals_rows.append([tid, "2", f"nm{idx + 100:07d}", "actress", r"\N", '["Blake"]'])
    _write_gz_tsv(
        raw_dir / "title.principals.tsv.gz",
        ["tconst", "ordering", "nconst", "category", "job", "characters"],
        principals_rows,
    )

    # First 6 films in MovieSum JSON format
    moviesum_records = [
        {
            "movie_name": title,
            "script": (
                "INT. LAB - DAY\n"
                "ALEX\n"
                "We trust each other and help the team.\n"
                "BLAKE\n"
                "I promise to protect you.\n\n"
                "EXT. ROOFTOP - NIGHT\n"
                "ALEX\n"
                "You lied and tried to betray me!\n"
                "BLAKE\n"
                "Never fight a rival alone.\n"
            ),
        }
        for _, title, _ in specs[:6]
    ]
    (raw_dir / "moviesum_train.json").write_text(json.dumps(moviesum_records), encoding="utf-8")

    # Remaining 6 films in STAGE JSONL format (+ 1 duplicate of specs[0] to test dedup)
    stage_lines = []
    for _, title, _ in [specs[0], *specs[6:]]:
        stage_lines.append(
            json.dumps(
                {
                    "title": title,
                    "scenes": [
                        {
                            "heading": "INT. SAFEHOUSE - NIGHT",
                            "utterances": [
                                {"speaker": "ALEX", "text": "We agree to work together as allies."},
                                {"speaker": "BLAKE", "text": "I support the plan."},
                            ],
                        },
                        {
                            "heading": "INT. VAULT - NIGHT",
                            "utterances": [
                                {"speaker": "ALEX", "text": "You betray me and steal the key!"},
                                {"speaker": "BLAKE", "text": "Fight me if you dare."},
                            ],
                        },
                    ],
                }
            )
        )
    (raw_dir / "stage_corpus.jsonl").write_text("\n".join(stage_lines) + "\n", encoding="utf-8")


def test_prepare_real_corpus_cli_stratified_splits(tmp_path: Path) -> None:
    prep = _load_prepare_script_module()
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "real_corpus"
    _build_synthetic_raw_dir(raw_dir)

    exit_code = prep.main(
        [
            "--data-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--min-votes",
            "100",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0

    train = load_corpus_jsonl(out_dir / "train.jsonl", allowed_root=out_dir)
    val = load_corpus_jsonl(out_dir / "val.jsonl", allowed_root=out_dir)
    test = load_corpus_jsonl(out_dir / "test.jsonl", allowed_root=out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    # Deduplication: 12 unique films despite duplicate in STAGE
    assert manifest["total_films"] == 12
    assert manifest["extraction_mode"] == "heuristic"
    assert len(train) + len(val) + len(test) == 12

    # Disjoint splits by imdb_title_id
    train_ids = {f.imdb_title_id for f in train}
    val_ids = {f.imdb_title_id for f in val}
    test_ids = {f.imdb_title_id for f in test}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Every one of the 3 genres is represented in train, val, and test (stratified!)
    expected_genres = {Genre.SCIFI, Genre.THRILLER, Genre.HEIST}
    assert {f.genre for f in train} == expected_genres
    assert {f.genre for f in val} == expected_genres
    assert {f.genre for f in test} == expected_genres

    # Verify IMDb alignment persisted through JSONL serialization
    sample_film = train[0]
    assert sample_film.imdb_title_id.startswith("tt")
    assert all(n.imdb_person_id is not None and n.imdb_person_id.startswith("nm") for n in sample_film.scenes[0].nodes)


def test_prepare_real_corpus_cli_with_llm_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep = _load_prepare_script_module()
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "real_corpus_llm"
    _build_synthetic_raw_dir(raw_dir)

    def failing_urlopen(req: Any, timeout: float = 30.0) -> Any:
        raise urllib_error.URLError("Connection refused")

    monkeypatch.setattr("cinema_narrative_gnn.llm_extractor.urllib_request.urlopen", failing_urlopen)

    exit_code = prep.main(
        [
            "--data-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--limit",
            "6",
            "--llm-base-url",
            "http://127.0.0.1:19999/v1",
            "--llm-max-retries",
            "1",
        ]
    )
    assert exit_code == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extraction_mode"] == "llm"
    assert manifest["total_films"] == 6
    assert manifest["llm_stats"]["scenes_fallback"] == 12
    assert manifest["llm_stats"]["scenes_llm_ok"] == 0


def _mk_film(tid: str, title: str, genre: Genre) -> FilmGraphSequence:
    return FilmGraphSequence(imdb_title_id=tid, title=title, genre=genre, rating=7.0, scenes=[])


def test_franchise_base_title_normalization() -> None:
    prep = _load_prepare_script_module()
    base = prep.franchise_base_title
    assert base("The Matrix") == base("The Matrix Reloaded") == base("The Matrix Revolutions")
    assert base("Foo: Part II") == base("Foo 2") == base("Foo III") == "foo"
    assert base("Heat") != base("Heat Wave Story")


def test_franchise_clusters_never_leak_across_splits() -> None:
    prep = _load_prepare_script_module()
    films = [
        _mk_film("tt0000001", "The Matrix", Genre.SCIFI),
        _mk_film("tt0000002", "The Matrix Reloaded", Genre.SCIFI),
        _mk_film("tt0000003", "The Matrix Revolutions", Genre.SCIFI),
        _mk_film("tt0000004", "Heist: Part II", Genre.HEIST),
        _mk_film("tt0000005", "Heist", Genre.HEIST),
    ]
    films += [_mk_film(f"tt01{i:05d}", f"Solo Film {chr(97 + i)}x", Genre.SCIFI) for i in range(10)]
    films += [_mk_film(f"tt02{i:05d}", f"Other Piece {chr(97 + i)}y", Genre.HEIST) for i in range(8)]
    for seed in range(10):
        train, val, test = prep.stratified_split_films(films, seed=seed)
        assert len(train) + len(val) + len(test) == len(films)
        where = {f.imdb_title_id: n for n, fs in (("a", train), ("b", val), ("c", test)) for f in fs}
        assert len({where["tt0000001"], where["tt0000002"], where["tt0000003"]}) == 1
        assert where["tt0000004"] == where["tt0000005"]
    assert prep.stratified_split_films(films, seed=3) == prep.stratified_split_films(films, seed=3)
    assert len(prep.group_franchise_clusters(films)) == 2 + 10 + 8


def test_franchise_clusters_merge_on_shared_top_cast() -> None:
    prep = _load_prepare_script_module()

    class _M:
        def __init__(self, pid: str, rank: int) -> None:
            self.imdb_person_id, self.billing_rank = pid, rank

    class _R:
        def __init__(self, ids: list[str]) -> None:
            self.cast = [_M(p, i) for i, p in enumerate(ids, 1)]

    class _Idx:
        titles_by_id = {
            "tt1": _R(["nm1", "nm2", "nm3"]),
            "tt2": _R(["nm2", "nm1", "nm9"]),
            "tt3": _R(["nm1", "nm7", "nm8"]),
        }

    films = [
        _mk_film("tt1", "Alpha", Genre.THRILLER),
        _mk_film("tt2", "Beta Unrelated", Genre.THRILLER),
        _mk_film("tt3", "Gamma", Genre.THRILLER),
    ]
    clusters = prep.group_franchise_clusters(films, imdb_index=_Idx())
    assert sorted(len(c) for c in clusters) == [1, 2]


def test_prepare_real_corpus_manifest_records_franchise_leakage(tmp_path: Path) -> None:
    prep = _load_prepare_script_module()
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    _build_synthetic_raw_dir(raw_dir)
    assert prep.main(["--data-dir", str(raw_dir), "--out-dir", str(out_dir)]) == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["zero_franchise_leakage"] is True
    assert manifest["franchise_clusters"] >= 1


class _FakeResp:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_hf_token_env_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    prep = _load_prepare_script_module()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert prep.get_hf_token() is None
    monkeypatch.setenv("HF_TOKEN", "  hf_secret  ")
    assert prep.get_hf_token() == "hf_secret"


def test_hf_download_sends_bearer_and_never_logs_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    prep = _load_prepare_script_module()
    seen: list[str | None] = []

    def fake_urlopen(req: Any, timeout: float = 0) -> Any:
        seen.append(req.get_header("Authorization"))
        raise urllib_error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(prep.urllib_request, "urlopen", fake_urlopen)
    monkeypatch.setitem(__import__("sys").modules, "datasets", None)
    with caplog.at_level("WARNING"):
        result = prep.download_hf_dataset_jsonl("allenai/stage", tmp_path / "s.jsonl", token="hf_topsecret")
    assert result is None
    assert seen == ["Bearer hf_topsecret"]
    assert "hf_topsecret" not in caplog.text
    assert "HF_TOKEN" in caplog.text


def test_hf_download_unset_token_warns_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    prep = _load_prepare_script_module()
    seen: list[str | None] = []

    def fake_urlopen(req: Any, timeout: float = 0) -> Any:
        seen.append(req.get_header("Authorization"))
        raise urllib_error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(prep.urllib_request, "urlopen", fake_urlopen)
    monkeypatch.setitem(__import__("sys").modules, "datasets", None)
    with caplog.at_level("WARNING"):
        assert prep.download_hf_dataset_jsonl("allenai/stage", tmp_path / "s.jsonl") is None
    assert seen == [None]
    assert "gated" in caplog.text and "HF_TOKEN" in caplog.text
