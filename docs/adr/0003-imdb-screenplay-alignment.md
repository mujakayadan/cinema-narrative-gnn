# 0003. Separate IMDb entity priors from screenplay scene streams

## Status

Accepted

## Context

IMDb public datasets (`title.basics.tsv`, `title.principals.tsv`, `title.ratings.tsv`) provide canonical `tt*` title IDs, `nm*` person IDs, genres, and billing ranks, but do not contain scene-by-scene dialogue or timestamps. Conversely, open screenplay corpora (MovieSum, SummScreen, STAGE) have scene structure without canonical IMDb entity graphs or ratings (FR-01, NFR-04).

## Decision

The ingestion pipeline separates macro entity resolution (IMDb TSVs) from micro temporal graph extraction (screenplays/MovieGraphs), joining them via a deterministic alignment layer keyed on `imdb_title_id` (`tt*`) and character/cast billing rank. Synthetic multi-genre generation (`dataset.py`) shares the exact `FilmGraphSequence` schema for offline testing and CI without distributing copyrighted scripts.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Store raw screenplays inside the repo | Self-contained real dataset | Copyright/licensing risk; bloats repository | Violates open-source licensing and repo hygiene |
| Scrape IMDb pages directly at runtime | Richer plot synopses | Brittle HTML scraping; violates rate/ToS constraints | Non-reproducible and fragile in CI |

## Consequences

- Easier: Repository remains MIT-licensed, lightweight, and deterministic in CI while supporting plug-in real IMDb + screenplay datasets locally.
- Harder: Real-world corpus evaluation requires a local data-prep step to join user-downloaded IMDb TSVs with open screenplay datasets.
- Tasks: `T-002`, `T-003`.
