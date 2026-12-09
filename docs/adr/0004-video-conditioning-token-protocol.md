# 0004. Compile scene graphs into entity-memory tokens and spatial constraints

## Status

Accepted

## Context

Long-horizon video generators (90–180 minute target) suffer from character identity drift and relationship amnesia when conditioned solely on sliding-window text prompts (FR-05, NFR-03).

## Decision

`video_conditioning.py` compiles each `FilmGraphSequence` into a `VideoConditioningPlan` consisting of scene-level `EntityMemoryToken` packets (persistent `character_id`, archetype, valence, agency, and truncated GRU latent state) and `RelationalSpatialConstraint` directives (camera framing and gaze rules derived from `edge_type`, `sign`, and `power_asymmetry`), scored by the Narrative Critic $\mathcal{C}(G^{(F)})$.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Natural-language scene prompts only | Works with off-the-shelf T2V models | Loses numeric valence/power continuity across 100+ scenes | Suffers from prompt drift and inconsistent blocking |
| Pixel-level keyframe conditioning | Direct visual anchor | Requires pre-rendered keyframes; couples story planning to a specific pixel generator | Too rigid for iterative story editing |

## Consequences

- Easier: Decouples narrative world-modeling from specific video diffusion backbones; allows pre-flight coherence scoring before expensive video rendering.
- Harder: Downstream video generators must implement cross-attention adapters to consume `EntityMemoryToken` vectors.
- Tasks: `T-006`, `T-007`.
