# 0001. Record architecture decisions

## Status

Accepted

## Context

`cinema-narrative-gnn` spans a research Python package, an IMDb-to-screenplay ingestion pipeline, a temporal graph neural network (`NarrativeTGN`), a video-conditioning compiler, and a LaTeX manuscript. Architectural choices made during early prototyping affect reproducibility, data licensing, model scaling, and downstream video-model integration.

## Decision

We record every significant architectural decision as a numbered Markdown file under `docs/adr/NNNN-<decision>.md` following the project's ADR template. Each ADR states its status (`Proposed`, `Accepted`), context, decision, alternatives considered, and consequences, and is indexed in `ARCHITECTURE.md` §17.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Inline decisions in README.md | Single file to read | Mixes user onboarding with engineering trade-offs; hard to track revisions | Clutters README and lacks structured alternatives |
| Wiki or external Notion pages | Rich formatting | Drifts from code; unavailable offline or in git diffs | Violates repo-local single source of truth |

## Consequences

- Easier: New contributors and AI sessions can inspect the rationale behind every major boundary without re-litigating settled trade-offs.
- Harder: Decision changes require updating the corresponding ADR alongside code changes.
- Tasks: `T-001`.
