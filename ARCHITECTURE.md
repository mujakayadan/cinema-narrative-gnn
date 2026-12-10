# NarrativeGraph architecture

NarrativeGraph is a temporal attributed character-relationship graph neural network (`NarrativeTGN`) framework and accompanying research codebase for modeling full-length films from beginning to end. It aligns IMDb entity metadata (`tt*` titles, `nm*` cast, genres) with scene-indexed narrative interactions, learns signed character-relationship dynamics over normalized narrative time $\tau \in [0, 1]$, mines interpretable "Favorite Movie DNA" motifs, and compiles predicted scene graphs into entity-memory tokens and spatial framing constraints for long-form video generation.

| | |
|---|---|
| Owner | Muja Kayadan |
| Repository | `mujakayadan/cinema-narrative-gnn` |
| Platform | Local Python 3.11+ / `uv` workstation (optional GPU PyTorch node + GitHub CI) |
| Status | Active |

## 1. Context and scope

### In scope

- Temporal attributed character-relationship graph schema (`FilmGraphSequence`, `SceneGraph`, `CharacterNode`, `RelationshipEdge`).
- Multi-genre synthetic IMDb-aligned corpus generator and future streaming IMDb TSV + screenplay (MovieSum/STAGE) alignment pipeline.
- `NarrativeTGN` reference model with signed relational message passing, GRU node memory, and sinusoidal act-phase encoding.
- Temporal narrative motif miner and cosine-similarity "Favorite Movie DNA" retrieval.
- `VideoConditioningPlan` compiler (`EntityMemoryToken` + `RelationalSpatialConstraint`) and Narrative Critic ($\mathcal{C}$).
- Reproducible LaTeX manuscript (`paper/main.tex`) with verified BibTeX (`paper/refs.bib`) and empirical figures.

### Out of scope

- Training or hosting a full-length pixel-level video diffusion model inside this repository.
- Distributing copyrighted movie screenplays or raw video files in git.
- Scraping IMDb web pages at runtime.

### Constraints

- Zero runtime secrets required for core synthetic benchmarks; optional tokens (`ZENODO_TOKEN`, `SEMANTIC_SCHOLAR_API_KEY`) live only in environment variables or Bitwarden.
- Pure MIT-licensed codebase with exact pinned dependencies in `pyproject.toml` and `uv.lock`.
- Reproducible offline CI execution in under 60 seconds.

### Success metrics

| Metric | Target | Measured by |
|---|---|---|
| Held-out genre classification accuracy | >= 85% | `evaluate_model` in `scripts/run_study.py` |
| Next-scene edge-sign prediction accuracy | >= 85% | `evaluate_model` in `scripts/run_study.py` |
| Automated test pass rate | 100% | `uv run pytest -v` |
| Manuscript build health | 0 LaTeX errors, 0 undefined citations | `latex_preview` / `pdflatex` + `biber` |

## 2. Requirements

### Functional

| ID | Requirement | Actor | Priority |
|---|---|---|---|
| FR-01 | Represent films as scene-indexed temporal attributed character graphs aligned with IMDb `tt*`/`nm*` IDs | Researcher | Must |
| FR-02 | Train `NarrativeTGN` with separate cooperative (+1) and adversarial (-1) message channels and GRU memory | Researcher | Must |
| FR-03 | Classify film genre, forecast next-scene edge signs, and score narrative coherence ($\mathcal{C}$) | Researcher | Must |
| FR-04 | Extract temporal narrative motifs and retrieve structurally similar films via Narrative DNA | Filmmaker / Analyst | Must |
| FR-05 | Compile `FilmGraphSequence` into `VideoConditioningPlan` (`EntityMemoryToken` + `RelationalSpatialConstraint`) | Video Pipeline | Must |

### Non-functional

| ID | Quality | Requirement | Target | Measured by |
|---|---|---|---|---|
| NFR-01 | Availability / Reproducibility | Offline benchmark and test suite run deterministically without network access | 100% deterministic under fixed seed | `uv run pytest -v` |
| NFR-02 | Performance | Reference benchmark (180 films, 25 epochs) completes on CPU workstation | <= 60 s wall-clock | `scripts/run_study.py` timing |
| NFR-03 | Interoperability | Conditioning output conforms to explicit typed schema (`VideoConditioningPlan`) | 100% schema-valid JSON/dataclass | `tests/test_pipeline.py` |
| NFR-04 | Maintainability & Compliance | No copyrighted scripts or secrets in git; dependencies pinned | 0 violations | CI checks and `pyproject.toml` |

## 3. Use cases

```mermaid
flowchart LR
  researcher["Researcher"]
  filmmaker["Filmmaker / Video Pipeline"]
  subgraph system["NarrativeGraph"]
    uc1(["UC-01 Build temporal film graph"])
    uc2(["UC-02 Train NarrativeTGN and evaluate"])
    uc3(["UC-03 Mine motifs and Movie DNA"])
    uc4(["UC-04 Compile video conditioning plan"])
  end
  researcher --- uc1
  researcher --- uc2
  researcher --- uc3
  filmmaker --- uc3
  filmmaker --- uc4
  uc4 -. includes .-> uc2
```

| ID | Use case | Actor | Trigger | Main flow | Alternate flows | Realizes |
|---|---|---|---|---|---|---|
| UC-01 | Build temporal film graph | Researcher | Dataset generation or ingestion run | Generate or parse scene snapshots with normalized $\tau_t$ and signed edges | Missing IMDb ID falls back to synthetic ID | FR-01, NFR-04 |
| UC-02 | Train NarrativeTGN and evaluate | Researcher | CLI study run | Train GRU memory + signed attention + genre/edge heads; log metrics | Early stop on NaN loss | FR-02, FR-03, NFR-02 |
| UC-03 | Mine motifs and Movie DNA | Researcher / Filmmaker | Query film selected | Extract 5 motif counts + arc vector; rank corpus by cosine similarity | Film with < 3 scenes returns zero motif vector | FR-04 |
| UC-04 | Compile video conditioning plan | Filmmaker / Video Pipeline | Plan export requested | Encode film states, compute coherence $\mathcal{C}$, emit tokens and framing rules | Off-screen characters (`presence <= 0.5`) omitted from frame tokens | FR-05, NFR-03 |

## 4. System context

```mermaid
flowchart LR
  user["Researcher / Filmmaker<br/>[Person]"]
  sys["NarrativeGraph<br/>[Python Package & Paper]"]
  imdb["IMDb Public TSVs & Screenplays<br/>[External Data]"]
  video["Long-Form Video Generator<br/>[Downstream System]"]
  user -->|"Runs CLI / Python API"| sys
  sys -->|"Reads TSV / JSON locally"| imdb
  sys -->|"Emits VideoConditioningPlan"| video
```

## 5. Containers

```mermaid
flowchart TB
  subgraph boundary["NarrativeGraph"]
    ingest["Graph Builder<br/>[schema.py, dataset.py]"]
    model["NarrativeTGN Engine<br/>[model.py]"]
    miner["Motif & DNA Miner<br/>[motifs.py]"]
    cond["Video Conditioning Compiler<br/>[video_conditioning.py]"]
    paper["LaTeX Manuscript & Figures<br/>[paper/main.tex, scripts/run_study.py]"]
  end
  ingest -->|"FilmGraphSequence"| model
  ingest -->|"FilmGraphSequence"| miner
  model -->|"Latent states & coherence"| cond
  model -->|"Metrics"| paper
  miner -->|"Motif matrix"| paper
```

### Graph Builder (`src/cinema_narrative_gnn/schema.py`, `dataset.py`, `imdb_loader.py`, `screenplay_parser.py`, `llm_extractor.py`)

- **Responsibility:** Defines `CharacterNode`, `RelationshipEdge`, `SceneGraph`, `FilmGraphSequence`, NetworkX conversion, synthetic corpus generation, streaming IMDb TSV entity indexing (`imdb_loader.py`), unified MovieSum/STAGE screenplay parsing (`screenplay_parser.py`), JSONL corpus serialization (`save_corpus_jsonl`/`load_corpus_jsonl`), and optional OpenAI-compatible LLM relation extraction with heuristic fallback (`LLMScreenplayExtractor`).
- **Technology:** Python 3.11+, `numpy==2.2.4`, `networkx==3.4.2`, stdlib `urllib.request`.
- **Scaling unit:** Single-process streaming per film.

### NarrativeTGN Engine (`src/cinema_narrative_gnn/model.py`, `pyg_model.py`, `ablations.py`)

- **Responsibility:** Signed relational message passing, per-character GRU memory, sinusoidal act-phase encoding $\phi(\tau)$ with optional learned 3-act phase head, genre/edge-sign readout, Narrative Critic $\mathcal{C}(G)$, ablation baselines (`static_gnn`, `unsigned_tgn`, `no_act_phase_tgn`, `full_narrative_tgn`), and Act-II counterfactual edge-flip evaluation (`run_counterfactual_edge_flip`).
- **Technology:** Python + `numpy==2.2.4` reference backend and optional GPU/CPU PyTorch backend (`TorchNarrativeTGN` in `pyg_model.py`, `torch` optional extra, safe `weights_only=True` checkpoints).
- **Scaling unit:** Film-level sequence pass (CPU) or mini-batch GPU training (CUDA RTX 5070 / RTX 6000 Ada).

### Motif & DNA Miner (`src/cinema_narrative_gnn/motifs.py`)

- **Responsibility:** Extracts `betrayal_triangle`, `mentor_handoff`, `act2_isolation`, `ensemble_convergence`, and `reconciliation_arc`, and computes Narrative DNA vectors.
- **Technology:** Python + `numpy==2.2.4`.

### Video Conditioning Compiler (`src/cinema_narrative_gnn/video_conditioning.py`, `conditioning_adapter.py`, `schemas/video_conditioning_plan.v1.json`)

- **Responsibility:** Compiles scene graphs and `NarrativeTGN`/`TorchNarrativeTGN` states into `VideoConditioningPlan` (`EntityMemoryToken` + `RelationalSpatialConstraint`), validates/exports against JSON Schema Draft 2020-12 (`schemas/video_conditioning_plan.v1.json`), compiles multi-shot conditioning packets for open-weight video diffusion pipelines (`wan2.1`, `ltx-video`, `diffusers`), and runs the Narrative Critic continuity-rejection benchmark (`benchmark_narrative_critic`).
- **Technology:** Python dataclasses, stdlib JSON Schema v1 validator, NumPy statistical scoring.

### LaTeX Manuscript & Figures (`paper/`, `scripts/run_study.py`)

- **Responsibility:** Generates empirical plots (`matplotlib==3.10.1`), TikZ architecture diagram, and compiles `paper/main.pdf`.
- **Technology:** MiKTeX (`pdflatex`, `biber`), `matplotlib==3.10.1`.

## 6. Deployment

![Production deployment](docs/architecture/production.png)

| Service | Purpose | Configuration | Environments |
|---|---|---|---|
| IMDb TSVs and Screenplays | Source metadata and scripts | Local read-only data directory outside git | Local workstation |
| Graph Builder | Scene graph construction | Python 3.13 via `uv` virtual environment | Local / CI |
| NarrativeTGN and Motif Miner | Training, evaluation, motif extraction | CPU (`numpy`), optional GPU (`torch`) | Local / CI |
| Video Conditioning Compiler | Conditioning token export | Stateless Python module | Local / CI |
| Checkpoints and LaTeX PDF | Outputs, figures, compiled manuscript | `paper/figures/` and `paper/main.pdf` | Local / Git / Zenodo |

## 7. Runtime flows

### Training and conditioning compilation

```mermaid
sequenceDiagram
  autonumber
  actor R as Researcher
  participant D as Dataset Builder
  participant M as NarrativeTGN
  participant C as Conditioning Compiler
  R->>D: generate_synthetic_film_corpus(180)
  D-->>R: train_films (126), test_films (54)
  R->>M: train_narrative_tgn(train_films, epochs=25)
  M-->>R: trained model, loss_history
  R->>M: evaluate_model(test_films)
  alt accuracy >= threshold
    M-->>R: EvaluationMetrics
    R->>C: compile_video_conditioning_plan(film, model)
    C-->>R: VideoConditioningPlan
  else NaN or divergence
    M-->>R: Raise / log diagnostic error
  end
```

## 8. Data

```mermaid
erDiagram
  FILM_GRAPH_SEQUENCE ||--|{ SCENE_GRAPH : contains
  SCENE_GRAPH ||--|{ CHARACTER_NODE : has_active
  SCENE_GRAPH ||--o{ RELATIONSHIP_EDGE : has_edges
```

| Entity | Owner | Classification | Retention | Encryption | Key access patterns |
|---|---|---|---|---|---|
| `FilmGraphSequence` | Graph Builder | Public / Synthetic | In-memory or local JSON | N/A | Indexed by `imdb_title_id`, iterated sequentially |
| `SceneGraph` | Graph Builder | Public / Synthetic | In-memory | N/A | Ordered by `scene_index` / `narrative_time` |
| `VideoConditioningPlan` | Conditioning Compiler | Internal | Exported per run | N/A | Iterated frame-by-frame by video generator |

## 9. Interfaces

- **Python Library API:** Exported from `cinema_narrative_gnn.__init__`:
  - Corpus & ingestion: `generate_synthetic_film_corpus`, `load_imdb_entity_index`, `parse_screenplay_to_film_graph`, `load_moviesum_json`, `load_stage_jsonl`, `LLMScreenplayExtractor`, `save_corpus_jsonl`, `load_corpus_jsonl`.
  - Modeling & ablations: `NarrativeTGN`, `train_narrative_tgn`, `evaluate_model`, plus lazy optional PyTorch exports (`TorchNarrativeTGN`, `train_torch_narrative_tgn`, `evaluate_torch_model`, `run_ablation_suite`, `run_counterfactual_edge_flip`, `TORCH_AVAILABLE`).
  - Motifs & conditioning: `extract_temporal_motifs`, `compute_film_dna`, `find_similar_films`, `compile_video_conditioning_plan`, `export_conditioning_plan_json`, `validate_conditioning_plan_dict`, `compile_multishot_video_prompts`, `benchmark_narrative_critic`.
- **CLI Entry Points:**
  - `uv run python scripts/run_study.py` — reference NumPy study, `paper/figures/results_summary.json`, and PNG figures.
  - `uv run python scripts/prepare_real_corpus.py --download --data-dir data/raw --out-dir data/real_corpus` — real IMDb + MovieSum/STAGE JSONL corpus ingestion (optional `--llm-base-url` for local vLLM extraction).
  - `uv run python scripts/run_m3_experiments.py [--synthetic | --corpus-dir ...] --device auto --out-dir ...` — PyTorch `TorchNarrativeTGN` training, 5-variant ablation suite, counterfactual Act-II edge-flip evaluation, `results_m3.json`, and `table_m3.tex`.
  - `uv run python scripts/validate_video_conditioning.py --output-dir ... --backend wan2.1` — v1 schema export, multi-shot prompt compilation, and Narrative Critic rejection benchmark (`critic_benchmark.json`).
  - `scripts/do_gpu_launch.sh [setup|corpus|train|validate|all]` + `configs/do_rtx6000_ada.toml` — DigitalOcean RTX 6000 Ada / local RTX 5070 orchestration.
- **Conditioning Contract:** `VideoConditioningPlan` dataclass formally specified by JSON Schema Draft 2020-12 in `schemas/video_conditioning_plan.v1.json` (`schema_version: "1.0.0"`).

## 10. Security

- No authentication or network-facing server is exposed by default; optional local LLM extraction (`LLMScreenplayExtractor`) communicates over user-configured `--llm-base-url` with explicit timeouts and bounded retries.
- External IMDb TSVs, screenplay files, JSONL corpora, and conditioning export targets are treated as untrusted inputs: `validate_input_path` / `allowed_root` path-traversal guards, line-size caps, and strict JSON schema validation are enforced (`T-002`, `T-005`, `T-006`).
- PyTorch checkpoints in `pyg_model.py` load strictly with `weights_only=True` to prevent untrusted pickle execution.
- No real personal data or credentials are stored in code, tests, or fixtures.

### Threat model

| Boundary | Threat (STRIDE) | Scenario | Mitigation | Task |
|---|---|---|---|---|
| External TSV/JSON ingestion | Tampering / DoS | Malformed or oversized screenplay/TSV/JSONL file exhausts memory or escapes directory | Streaming parser with bounded line limits, `allowed_root` traversal guard, and strict schema validation | T-002, T-005, T-006 |
| Model checkpoint loading | Elevation of Privilege | Untrusted `.pt` checkpoint executes arbitrary pickle payload | `torch.load(..., weights_only=True)` in `TorchNarrativeTGN.load_checkpoint` | T-004, T-005 |
| Python dependencies | Supply chain | Compromised or floating transitive package | Exact version pins in `pyproject.toml` and committed `uv.lock` | T-005 |
| BibTeX / LaTeX pipeline | Integrity | Fabricated citations or shell-escape injection | `research_save` verified DOIs only; `pdflatex` run with shell-escape disabled | T-001 |

## 11. Observability

| SLI | SLO | Window | Alert | Runbook |
|---|---|---|---|---|
| Unit & integration test pass rate | 100% | Per commit | `CI_TEST_FAILURE` | `docs/runbook.md` |
| Held-out genre accuracy | >= 85% | Per study run | `GENRE_ACC_BELOW_SLO` | `docs/runbook.md` |
| LaTeX PDF compilation | 0 errors | Per manuscript edit | `LATEX_BUILD_BROKEN` | `docs/runbook.md` |

## 12. Scalability and performance

- Reference NumPy implementation processes 180 films x 18 scenes x 25 epochs on CPU in ~35 seconds.
- Scaling to 1,000+ real feature-length screenplays (100–200 scenes each) is addressed by the batched PyTorch Geometric backend (`T-004`).

## 13. Resilience and disaster recovery

| Failure | Impact | Detection | Handling | RTO |
|---|---|---|---|---|
| Corrupted `.venv` or dependency drift | Tests fail to launch | `uv run pytest` error | Recreate `.venv` via `uv sync --extra dev` | 2 min |
| Broken LaTeX build | Paper PDF out of date | `latex_preview` error | Revert `paper/main.tex` or fix missing package | 5 min |

## 14. Environments and delivery

- **Local Development:** `D:\Codes\cinema-narrative-gnn` managed with `uv`.
- **GitOps Branch Model:** Feature branches (`mujakayadan/<type>/<kebab-name>`) branched from `dev`, merged via PR to `dev`, and promoted from `dev` to `main`.
- **Publication:** `paper/main.tex` and `paper/main.pdf` follow `research-paper-publisher` for `mujakayadan/blog` and Zenodo DOI archival (`T-007`).

## 15. Cost

| Service | Environment | Assumption | Monthly estimate |
|---|---|---|---|
| Local workstation | Dev / Study | Existing developer hardware | \$0 |
| GitHub Actions (public repo) | CI | Standard Ubuntu runners | \$0 |
| Zenodo archival | Release | Open-access academic repository | \$0 |

## 16. Open source and dependencies

| Component | Purpose | Version | License | Scorecard | Verdict | Rationale |
|---|---|---|---|---|---|---|
| `numpy` | Tensor & GRU math | `2.2.4` | BSD-3-Clause | N/A | Adopt | Zero-overhead numerical core |
| `networkx` | Graph export & inspection | `3.4.2` | BSD-3-Clause | N/A | Adopt | Standard Python graph interchange |
| `matplotlib` | Empirical figures | `3.10.1` | PSF-based | N/A | Adopt | Deterministic publication plots |
| `pytest` | Test runner | `8.3.5` | MIT | N/A | Adopt | Clean fixture and assertion ergonomics |
| `torch` | Optional GPU backend | `2.6.0` | BSD-3-Clause | N/A | Trial | Needed for `T-004` real-corpus scaling |

| Exemplar | What this design takes from it | License |
|---|---|---|
| Temporal Graph Networks (TGN) | Per-node recurrent memory updated on timed events | MIT |
| MovieGraphs | Scene-level character attributes and typed interaction edges | Academic / Research |

## 17. Decisions

| ADR | Decision | Status |
|---|---|---|
| [0001](docs/adr/0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](docs/adr/0002-signed-temporal-gnn-architecture.md) | Use signed temporal graph networks with normalized narrative time | Accepted |
| [0003](docs/adr/0003-imdb-screenplay-alignment.md) | Separate IMDb entity priors from screenplay scene streams | Accepted |
| [0004](docs/adr/0004-video-conditioning-token-protocol.md) | Compile scene graphs into entity-memory tokens and spatial constraints | Accepted |

## 18. Risks

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Coreference errors in real screenplays corrupt character edges | Medium | High | Anchor character resolution to IMDb `nm*` billing ranks (`T-003`) | Muja Kayadan |
| Western 3-act bias in IMDb/Hollywood corpora | High | Medium | Replace fixed act boundaries with learned phase segmentation in future work | Muja Kayadan |

## 19. Glossary

| Term | Meaning |
|---|---|
| `NarrativeTGN` | Signed Temporal Graph Network with per-character GRU memory and act-phase encoding |
| Normalized narrative time ($\tau$) | Scene index scaled to $[0, 1]$ across a film's total scene count |
| Narrative DNA | Normalized vector of temporal motif counts and act-wise valence/tension curves |
| Narrative Critic ($\mathcal{C}$) | Mean log-likelihood of observed scene-to-scene edge transitions under `NarrativeTGN` |
| `EntityMemoryToken` | Persistent character identity and latent state packet exported for video diffusion |
