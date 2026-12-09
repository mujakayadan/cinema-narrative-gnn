# 0002. Use signed temporal graph networks with normalized narrative time

## Status

Accepted

## Context

Movie character graphs differ from standard social networks in two ways: (1) edges are signed and non-homophilous (cooperative alliances vs. adversarial rivalries and deception), and (2) raw wall-clock timestamps do not align dramatic beats across films of varying runtimes (FR-02, FR-03, NFR-02).

## Decision

`NarrativeTGN` represents each film as a sequence of scene-indexed snapshots $G_t = (V_t, E_t)$ indexed by normalized narrative time $\tau_t = t / \max(T-1, 1) \in [0, 1]$ with sinusoidal act-phase encoding $\phi(\tau_t)$, separate cooperative ($s_{ij} \ge 0$) and adversarial ($s_{ij} < 0$) message-passing matrices, and per-character GRU memory $\mathbf{m}_i(t)$ that persists across off-screen scenes.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Static co-occurrence GNN (GCN/GAT) | Simple batching, mature tooling | Collapses edge sign flips (ally to betrayer) into a single static graph | Cannot model story evolution or act-level pacing |
| Transformer over flattened scene text | Strong linguistic context | Quadratic cost over 150+ scenes; no explicit entity-level structural state | Fails to isolate character-pair relational topology |

## Consequences

- Easier: Captures sign flips, mentor exits, and Act-II isolation directly in latent character memory; enables counterfactual edge interventions.
- Harder: Sequential scene-by-scene recurrence limits intra-film parallelism during training.
- Tasks: `T-004`, `T-005`.
