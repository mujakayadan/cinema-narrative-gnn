# NarrativeGraph: Temporal Character-Relationship GNNs for Cinema & Long-Form Video Conditioning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-green.svg)](https://www.python.org/)

**Author:** Muja Kayadan

## Overview

`cinema-narrative-gnn` is a research codebase and accompanying paper ([`paper/main.tex`](paper/main.tex)) proposing a **Temporal Attributed Character-Relationship Graph Neural Network (NarrativeTGN)** for modeling full-length films from beginning to end.

Rather than treating movies as flat bags of scenes or static co-occurrence networks, `NarrativeGraph` models each film as a sequence of scene-indexed, signed, heterogeneous character graphs aligned with IMDb metadata:

- **Nodes ($V_t$):** Characters with static traits (archetype, billing centrality) and dynamic state trajectories (emotional valence, agency, screen presence).
- **Edges ($E_t$):** Directed, signed, typed relationships (alliance, rivalry, mentorship, deception, kinship) that evolve across normalized narrative time $\tau = t / T \in [0, 1]$.
- **Temporal GNN (`NarrativeTGN`):** Combines per-character recurrent state memory with signed relational message passing and narrative-phase positional encoding.
- **Motif & "Favorite Movie DNA" Miner:** Extracts recurring temporal subgraph motifs (e.g., betrayal triangles, mentor handoffs, Act-II isolation) to compare films and discover structural genre patterns.
- **Video-Conditioning Blueprint:** Compiles predicted scene-by-scene character graphs into structured entity-memory and spatial/relational conditioning tokens for future full-length video generation models.

## Repository Structure

```text
cinema-narrative-gnn/
├── paper/
│   ├── main.tex              # Research paper (LaTeX2e)
│   ├── refs.bib              # Verified BibTeX bibliography
│   ├── main.pdf              # Compiled manuscript
│   └── figures/              # Architecture TikZ diagram & empirical plots
├── scripts/
│   └── run_study.py          # Runs synthetic benchmark, motif mining, and generates figures
├── src/cinema_narrative_gnn/
│   ├── schema.py             # Temporal character-graph data structures & IMDb alignment
│   ├── dataset.py            # Synthetic & IMDb-aligned multi-genre film graph generator
│   ├── model.py              # NarrativeTGN (NumPy reference + optional PyTorch backend)
│   ├── motifs.py             # Temporal motif & "Favorite Movie DNA" pattern miner
│   └── video_conditioning.py # Scene-graph-to-video-conditioning compiler
└── tests/
    └── test_pipeline.py      # End-to-end unit and integration tests
```

## Quickstart

```bash
uv sync --extra dev
uv run pytest
uv run python scripts/run_study.py
```

## Citation

If you use this work, please cite the accompanying paper in `paper/main.tex`.
