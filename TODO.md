# NarrativeGraph delivery plan

## Milestones

| ID | Milestone | Exit criteria | Target date |
|---|---|---|---|
| M1 | Foundation | Python package, synthetic corpus, NarrativeTGN reference model, unit tests, and 8-page paper compile cleanly | 2026-12-08 |
| M2 | Real IMDb + Screenplay Ingestion | IMDb TSV + MovieSum/STAGE alignment pipeline produces verified `FilmGraphSequence` artifacts for >= 500 real films | 2027-01-15 |
| M3 | PyTorch Geometric Scaling & Hardening | GPU-accelerated PyG NarrativeTGN trained on real corpus; counterfactual ablation & security/license audit pass | 2027-02-15 |
| M4 | Video Conditioning & Publication | Entity-memory conditioning adapter validated on multi-shot video generator; paper published to blog + Zenodo DOI | 2027-03-15 |

```mermaid
gantt
  title NarrativeGraph Delivery Plan
  dateFormat YYYY-MM-DD
  section M1 Foundation
  E-01 Core schema, TGN, and paper :done, e01, 2026-12-01, 2026-12-08
  section M2 Real Data Ingestion
  E-02 IMDb and screenplay alignment :e02, 2026-12-09, 37d
  section M3 PyG Scaling
  E-03 PyTorch Geometric training and ablations :e03, 2027-01-16, 30d
  section M4 Video Conditioning and Release
  E-04 Video adapter and Zenodo DOI :e04, 2027-02-16, 27d
```

## Definition of done

Every task is done when all of these hold, in addition to its own acceptance criteria:

- [ ] Code, tests, and documentation changes are merged into `dev` through a reviewed pull request with green CI.
- [ ] Unit tests cover the new behavior (`uv run pytest -v`).
- [ ] `ARCHITECTURE.md`, `docs/runbook.md`, and `paper/main.tex` match the change; any new decision has an ADR.
- [ ] Security and standards checks pass with no secrets, personal data, or unpinned dependencies committed.
- [ ] The task's acceptance criteria here are checked and the pull request references its issue.

## E-01 Core schema, TGN, and paper

- **Issue:** #1

Establish the temporal attributed character graph schema, reference NarrativeTGN model, motif miner, video conditioning compiler, and initial LaTeX manuscript.

### T-001 Establish repository, ADR practice, and reference NarrativeTGN

- **Issue:** #2
- **Milestone:** M1
- **Depends on:** none
- **Traces:** FR-01, FR-02, FR-03, FR-04, FR-05, NFR-01, NFR-02, ARCHITECTURE.md §5, §17
- **Estimate:** 2d

Implement `schema.py`, `dataset.py`, `model.py`, `motifs.py`, `video_conditioning.py`, unit tests in `tests/test_pipeline.py`, and ADRs `0001`–`0004`.

**Acceptance criteria**

- [x] `uv run pytest -v` passes all unit and integration tests.
- [x] `uv run python scripts/run_study.py` produces `results_summary.json` and paper figures.
- [x] `paper/main.pdf` compiles with zero errors and zero undefined citations.

## E-02 IMDb and screenplay alignment

- **Issue:** #3

Connect public IMDb TSV metadata (`title.basics`, `title.principals`, `title.ratings`) with open screenplay datasets (MovieSum, SummScreen, STAGE) to build a real-film temporal graph corpus.

### T-002 Build IMDb TSV streaming loader and entity index

- **Issue:** #4
- **Milestone:** M2
- **Depends on:** T-001
- **Traces:** FR-01, NFR-04, ARCHITECTURE.md §8 Data, ADR-0003
- **Estimate:** 2d

Add `src/cinema_narrative_gnn/imdb_loader.py` to stream gzipped IMDb TSVs without loading full tables into RAM, filtering feature films (`titleType == "movie"`) and indexing `tt*` and `nm*` identifiers.

**Acceptance criteria**

- [x] Streaming parser processes IMDb TSV fixtures in constant memory (`<= 512 MB` RSS).
- [x] Unit tests verify `tt*` and `nm*` join integrity and genre normalization.

### T-003 Build screenplay scene parser and coreference-to-edge extractor

- **Issue:** #5
- **Milestone:** M2
- **Depends on:** T-002
- **Traces:** FR-01, FR-02, ARCHITECTURE.md §7 Runtime flows, ADR-0003
- **Estimate:** 3d

Add `src/cinema_narrative_gnn/screenplay_parser.py` to segment screenplays into `SceneGraph` snapshots, resolve character mentions to IMDb billing ranks, and infer initial edge signs/types from dialogue and stage directions.

**Acceptance criteria**

- [x] Parser converts sample MovieSum/STAGE screenplays into valid `FilmGraphSequence` objects.
- [x] Normalized narrative time $\tau_t \in [0, 1]$ and act boundaries match scene ordering.

## E-03 PyTorch Geometric training and ablations

- **Issue:** #6

Scale `NarrativeTGN` from the NumPy reference implementation to a batched PyTorch Geometric backend with counterfactual ablations and CI hardening.

### T-004 Implement PyTorch Geometric NarrativeTGN backend

- **Issue:** #7
- **Milestone:** M3
- **Depends on:** T-003
- **Traces:** FR-02, FR-03, NFR-01, NFR-02, ARCHITECTURE.md §5 Containers, ADR-0002
- **Estimate:** 3d

Add an optional `torch`/`torch_geometric` backend in `src/cinema_narrative_gnn/pyg_model.py` supporting mini-batch GPU training over 500+ real films while preserving the exact `NarrativeTGN` interface.

**Acceptance criteria**

- [x] PyG backend matches or exceeds NumPy reference accuracy on the synthetic benchmark.
- [x] Checkpoint save/load round-trip is covered by automated tests.

### T-005 Run counterfactual edge perturbation and threat-model hardening

- **Issue:** #8
- **Milestone:** M3
- **Depends on:** T-004
- **Traces:** FR-03, FR-04, NFR-03, NFR-04, ARCHITECTURE.md §10 Security
- **Estimate:** 2d

Implement counterfactual edge-flip evaluation (measuring genre and ending sensitivity when key Act-II edges are perturbed), plus CI checks for pinned dependencies, input validation on external TSV/JSON files, and license compliance.

**Acceptance criteria**

- [x] Counterfactual sensitivity metrics are logged and tabulated in `paper/main.tex`.
- [x] Input path traversal and untrusted deserialization checks pass in CI.

## E-04 Video conditioning adapter and publication

- **Issue:** #9

Validate `VideoConditioningPlan` against an open multi-shot video generator and publish the final manuscript with a Zenodo DOI.

### T-006 Export JSON-Schema-validated EntityMemoryToken conditioning adapter

- **Issue:** #10
- **Milestone:** M4
- **Depends on:** T-004
- **Traces:** FR-05, NFR-03, ARCHITECTURE.md §9 Interfaces, ADR-0004
- **Estimate:** 2d

Define a versioned JSON schema (`schemas/video_conditioning_plan.v1.json`) for `VideoConditioningPlan` and add an adapter script that feeds scene-level tokens and spatial directives into a multi-shot video synthesis pipeline.

**Acceptance criteria**

- [x] Exported conditioning plans validate against `video_conditioning_plan.v1.json`.
- [x] Narrative Critic $\mathcal{C}(G^{(F)})$ rejects synthetic continuity-broken sequences (random edge shuffling) with statistically significant margin over coherent sequences.

### T-007 Publish paper to mujakayadan/blog and mint Zenodo DOI

- **Issue:** #11
- **Milestone:** M4
- **Depends on:** T-005, T-006
- **Traces:** NFR-04, ARCHITECTURE.md §14 Environments and delivery
- **Estimate:** 1d

Follow `research-paper-publisher` workflow: pre-reserve Zenodo DOI, stamp `paper/main.tex` and `meta.json`, compile `paper/main.pdf`, publish `.zenodo.json` + archive to Zenodo, and wire `.github/workflows/notify-blog.yml`.

**Acceptance criteria**

- [x] `paper/main.pdf` embeds the live Zenodo DOI and compiles with zero warnings.
- [x] `mujakayadan/blog` `importedPapersIntegrity.test.mjs` passes with the imported paper.
