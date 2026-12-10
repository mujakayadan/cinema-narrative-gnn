"""JSON-Schema v1 validation, multi-shot video prompt compilation, and Narrative Critic benchmark (T-006)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from cinema_narrative_gnn.schema import (
    EdgeType,
    FilmGraphSequence,
    Genre,
    RelationshipEdge,
    SceneGraph,
)
from cinema_narrative_gnn.video_conditioning import (
    EntityMemoryToken,
    RelationalSpatialConstraint,
    VideoConditioningFrame,
    VideoConditioningPlan,
)

SCHEMA_VERSION = "1.0.0"
DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "schemas" / "video_conditioning_plan.v1.json"
)

_VALID_GENRES: frozenset[str] = frozenset(g.value for g in Genre)
_VALID_EDGE_TYPES: frozenset[str] = frozenset(e.value for e in EdgeType)
_VALID_ACTS: frozenset[int] = frozenset({1, 2, 3})
_VALID_SIGNS: frozenset[int] = frozenset({-1, 1})

_PLAN_KEYS: frozenset[str] = frozenset(
    {"schema_version", "imdb_title_id", "title", "genre", "coherence_score", "frames"}
)
_FRAME_KEYS: frozenset[str] = frozenset(
    {
        "scene_index",
        "narrative_time",
        "act",
        "scene_tension",
        "entity_tokens",
        "spatial_constraints",
    }
)
_TOKEN_KEYS: frozenset[str] = frozenset(
    {"character_id", "archetype", "valence", "agency", "latent_state"}
)
_CONSTRAINT_KEYS: frozenset[str] = frozenset(
    {"source_id", "target_id", "relationship", "sign", "framing_directive"}
)

_BACKEND_CONFIGS: dict[str, dict[str, Any]] = {
    "wan2.1": {
        "model_id": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "num_frames": 81,
        "fps": 16,
        "guidance_scale": 5.0,
        "cross_attention_mode": "entity_id_ip_adapter",
    },
    "ltx-video": {
        "model_id": "Lightricks/LTX-Video",
        "num_frames": 97,
        "fps": 24,
        "guidance_scale": 3.5,
        "cross_attention_mode": "temporal_entity_tokens",
    },
    "diffusers": {
        "model_id": "diffusers/generic-video-pipeline",
        "num_frames": 49,
        "fps": 16,
        "guidance_scale": 6.0,
        "cross_attention_mode": "cross_attention_kwargs",
    },
}

_FRAMING_CAMERA_INSTRUCTIONS: dict[str, str] = {
    "split_focus_asymmetric_over_shoulder": (
        "asymmetric over-the-shoulder split-diopter framing with guarded eye-line"
    ),
    "elevated_two_shot_mentor_foreground": (
        "elevated two-shot placing mentor in foreground authority plane"
    ),
    "balanced_two_shot": "balanced eye-level two-shot with reciprocal eye-line",
    "shot_reverse_shot_high_contrast_opposition": (
        "high-contrast shot/reverse-shot across opposing 180-degree axis"
    ),
    "warm_two_shot_shared_frame": (
        "warm shared-frame two-shot with cooperative sightlines"
    ),
}


class NarrativeCriticModel(Protocol):
    """Protocol satisfied by both NumPy NarrativeTGN and PyTorch TorchNarrativeTGN."""

    def score_narrative_coherence(self, film: FilmGraphSequence) -> float: ...


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def plan_to_dict(plan: VideoConditioningPlan) -> dict[str, Any]:
    """Serialize a VideoConditioningPlan dataclass to the v1 JSON contract dict."""
    return {
        "schema_version": SCHEMA_VERSION,
        "imdb_title_id": plan.imdb_title_id,
        "title": plan.title,
        "genre": plan.genre,
        "coherence_score": float(plan.coherence_score),
        "frames": [
            {
                "scene_index": int(frame.scene_index),
                "narrative_time": float(frame.narrative_time),
                "act": int(frame.act),
                "scene_tension": float(frame.scene_tension),
                "entity_tokens": [
                    {
                        "character_id": token.character_id,
                        "archetype": token.archetype,
                        "valence": float(token.valence),
                        "agency": float(token.agency),
                        "latent_state": [float(v) for v in token.latent_state],
                    }
                    for token in frame.entity_tokens
                ],
                "spatial_constraints": [
                    {
                        "source_id": c.source_id,
                        "target_id": c.target_id,
                        "relationship": c.relationship,
                        "sign": int(c.sign),
                        "framing_directive": c.framing_directive,
                    }
                    for c in frame.spatial_constraints
                ],
            }
            for frame in plan.frames
        ],
    }


def _check_keys(
    obj: Mapping[str, Any],
    required_keys: frozenset[str],
    location: str,
    errors: list[str],
) -> None:
    present = set(obj.keys())
    missing = sorted(required_keys - present)
    extra = sorted(present - required_keys)
    if missing:
        errors.append(f"{location}: missing required keys {missing}")
    if extra:
        errors.append(f"{location}: unexpected keys {extra}")


def collect_conditioning_plan_errors(payload: Any) -> list[str]:
    """Validate a candidate VideoConditioningPlan dict against the v1 schema contract.

    Uses Python stdlib only so no third-party schema dependency is required.
    Returns a list of human-readable error strings (empty when valid).
    """
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return ["root: payload must be a JSON object"]

    _check_keys(payload, _PLAN_KEYS, "root", errors)

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"root.schema_version: expected {SCHEMA_VERSION!r}, got {payload.get('schema_version')!r}"
        )

    if not _is_non_empty_str(payload.get("imdb_title_id")):
        errors.append("root.imdb_title_id: must be a non-empty string")

    if not _is_non_empty_str(payload.get("title")):
        errors.append("root.title: must be a non-empty string")

    genre = payload.get("genre")
    if not isinstance(genre, str) or genre not in _VALID_GENRES:
        errors.append(
            f"root.genre: expected one of {sorted(_VALID_GENRES)}, got {genre!r}"
        )

    if not _is_finite_number(payload.get("coherence_score")):
        errors.append("root.coherence_score: must be a finite number")

    frames = payload.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        errors.append("root.frames: must be a non-empty list")
        return errors

    for f_idx, frame in enumerate(frames):
        f_loc = f"frames[{f_idx}]"
        if not isinstance(frame, Mapping):
            errors.append(f"{f_loc}: must be a JSON object")
            continue
        _check_keys(frame, _FRAME_KEYS, f_loc, errors)

        scene_index = frame.get("scene_index")
        if not _is_strict_int(scene_index) or scene_index < 0:
            errors.append(f"{f_loc}.scene_index: must be an integer >= 0")

        narrative_time = frame.get("narrative_time")
        if not _is_finite_number(narrative_time) or not (0.0 <= float(narrative_time) <= 1.0):
            errors.append(f"{f_loc}.narrative_time: must be a number in [0.0, 1.0]")

        act = frame.get("act")
        if not _is_strict_int(act) or act not in _VALID_ACTS:
            errors.append(f"{f_loc}.act: must be an integer in {{1, 2, 3}}")

        scene_tension = frame.get("scene_tension")
        if not _is_finite_number(scene_tension) or not (0.0 <= float(scene_tension) <= 1.0):
            errors.append(f"{f_loc}.scene_tension: must be a number in [0.0, 1.0]")

        tokens = frame.get("entity_tokens")
        if not isinstance(tokens, list):
            errors.append(f"{f_loc}.entity_tokens: must be a list")
        else:
            for t_idx, token in enumerate(tokens):
                t_loc = f"{f_loc}.entity_tokens[{t_idx}]"
                if not isinstance(token, Mapping):
                    errors.append(f"{t_loc}: must be a JSON object")
                    continue
                _check_keys(token, _TOKEN_KEYS, t_loc, errors)

                if not _is_non_empty_str(token.get("character_id")):
                    errors.append(f"{t_loc}.character_id: must be a non-empty string")
                if not _is_non_empty_str(token.get("archetype")):
                    errors.append(f"{t_loc}.archetype: must be a non-empty string")

                valence = token.get("valence")
                if not _is_finite_number(valence) or not (-1.0 <= float(valence) <= 1.0):
                    errors.append(f"{t_loc}.valence: must be a number in [-1.0, 1.0]")

                agency = token.get("agency")
                if not _is_finite_number(agency) or not (0.0 <= float(agency) <= 1.0):
                    errors.append(f"{t_loc}.agency: must be a number in [0.0, 1.0]")

                latent = token.get("latent_state")
                if not isinstance(latent, list) or len(latent) == 0:
                    errors.append(f"{t_loc}.latent_state: must be a non-empty list of numbers")
                elif not all(_is_finite_number(v) for v in latent):
                    errors.append(f"{t_loc}.latent_state: all entries must be finite numbers")

        constraints = frame.get("spatial_constraints")
        if not isinstance(constraints, list):
            errors.append(f"{f_loc}.spatial_constraints: must be a list")
        else:
            for c_idx, constraint in enumerate(constraints):
                c_loc = f"{f_loc}.spatial_constraints[{c_idx}]"
                if not isinstance(constraint, Mapping):
                    errors.append(f"{c_loc}: must be a JSON object")
                    continue
                _check_keys(constraint, _CONSTRAINT_KEYS, c_loc, errors)

                if not _is_non_empty_str(constraint.get("source_id")):
                    errors.append(f"{c_loc}.source_id: must be a non-empty string")
                if not _is_non_empty_str(constraint.get("target_id")):
                    errors.append(f"{c_loc}.target_id: must be a non-empty string")

                rel = constraint.get("relationship")
                if not isinstance(rel, str) or rel not in _VALID_EDGE_TYPES:
                    errors.append(
                        f"{c_loc}.relationship: expected one of {sorted(_VALID_EDGE_TYPES)}, got {rel!r}"
                    )

                sign = constraint.get("sign")
                if not _is_strict_int(sign) or sign not in _VALID_SIGNS:
                    errors.append(f"{c_loc}.sign: must be an integer in {{-1, 1}}")

                if not _is_non_empty_str(constraint.get("framing_directive")):
                    errors.append(f"{c_loc}.framing_directive: must be a non-empty string")

    return errors


def validate_conditioning_plan_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a VideoConditioningPlan payload against v1 contract; raise ValueError on failure."""
    errors = collect_conditioning_plan_errors(payload)
    if errors:
        formatted = "; ".join(errors[:10])
        suffix = f" (+{len(errors) - 10} more)" if len(errors) > 10 else ""
        raise ValueError(f"Invalid VideoConditioningPlan v1 payload: {formatted}{suffix}")
    return dict(payload)


def export_conditioning_plan_json(
    plan: VideoConditioningPlan,
    path: str | Path,
    *,
    allowed_root: Path | None = None,
) -> Path:
    """Validate and export a VideoConditioningPlan to a v1 JSON file."""
    payload = plan_to_dict(plan)
    validate_conditioning_plan_dict(payload)

    target = Path(path).resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Output path {target} escapes allowed root {root_resolved}") from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def _describe_character_state(token: EntityMemoryToken) -> str:
    if token.valence >= 0.3:
        affect = "composed, hopeful"
    elif token.valence <= -0.3:
        affect = "strained, somber"
    else:
        affect = "guarded, neutral"

    if token.agency >= 0.7:
        posture = "assertive decisive posture"
    elif token.agency <= 0.35:
        posture = "hesitant reactive posture"
    else:
        posture = "measured attentive posture"

    return f"<ent:{token.character_id}> ({token.archetype}: {affect}, {posture})"


def _camera_instruction(constraint: RelationalSpatialConstraint) -> str:
    base = _FRAMING_CAMERA_INSTRUCTIONS.get(
        constraint.framing_directive,
        constraint.framing_directive.replace("_", " "),
    )
    polarity = "cooperative" if constraint.sign > 0 else "adversarial"
    return (
        f"{base} linking <ent:{constraint.source_id}> and <ent:{constraint.target_id}> "
        f"({constraint.relationship}, {polarity})"
    )


def _negative_drift_prompt(frame: VideoConditioningFrame) -> str:
    base_terms = [
        "character face morphing",
        "costume inconsistency",
        "identity swap",
        "broken 180-degree axis",
        "reversed gaze direction",
        "flickering lighting",
        "temporal jitter",
    ]
    neg_edges = sum(1 for c in frame.spatial_constraints if c.sign < 0)
    pos_edges = sum(1 for c in frame.spatial_constraints if c.sign > 0)
    if neg_edges > pos_edges:
        base_terms.append("unmotivated warm embrace")
    elif pos_edges > neg_edges:
        base_terms.append("unmotivated hostile confrontation")
    return ", ".join(base_terms)


def compile_multishot_video_prompts(
    plan: VideoConditioningPlan,
    backend: str = "wan2.1",
) -> dict[str, Any]:
    """Compile a VideoConditioningPlan into multi-shot video diffusion conditioning packets.

    Supports open-weight video pipelines: ``wan2.1``, ``ltx-video``, and ``diffusers``.
    """
    backend_key = backend.strip().lower()
    if backend_key not in _BACKEND_CONFIGS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {sorted(_BACKEND_CONFIGS)}"
        )

    validate_conditioning_plan_dict(plan_to_dict(plan))

    # Build global persistent entity registry across all scenes
    entity_registry: dict[str, dict[str, Any]] = {}
    entity_token_ids: dict[str, int] = {}
    for frame in plan.frames:
        for token in frame.entity_tokens:
            if token.character_id not in entity_registry:
                token_id = len(entity_registry) + 1
                entity_token_ids[token.character_id] = token_id
                entity_registry[token.character_id] = {
                    "character_id": token.character_id,
                    "token_id": token_id,
                    "anchor_tag": f"<ent:{token.character_id}>",
                    "archetype": token.archetype,
                    "first_seen_scene": frame.scene_index,
                    "last_seen_scene": frame.scene_index,
                    "appearances": 1,
                }
            else:
                entry = entity_registry[token.character_id]
                entry["last_seen_scene"] = frame.scene_index
                entry["appearances"] += 1

    shots: list[dict[str, Any]] = []
    prev_char_ids: set[str] = set()

    for shot_idx, frame in enumerate(plan.frames):
        character_anchors = [
            {
                "character_id": token.character_id,
                "anchor_tag": f"<ent:{token.character_id}>",
                "archetype": token.archetype,
                "valence": float(token.valence),
                "agency": float(token.agency),
                "descriptor": _describe_character_state(token),
                "latent_state": [float(v) for v in token.latent_state],
            }
            for token in frame.entity_tokens
        ]

        blocking_directives = [
            {
                "source_id": c.source_id,
                "target_id": c.target_id,
                "relationship": c.relationship,
                "sign": int(c.sign),
                "framing_directive": c.framing_directive,
                "camera_instruction": _camera_instruction(c),
            }
            for c in frame.spatial_constraints
        ]

        tension_mood = (
            "high-stakes dramatic tension"
            if frame.scene_tension >= 0.7
            else "building narrative tension"
            if frame.scene_tension >= 0.4
            else "measured atmospheric pacing"
        )
        anchor_text = "; ".join(a["descriptor"] for a in character_anchors) or "establishing shot"
        blocking_text = (
            "; ".join(b["camera_instruction"] for b in blocking_directives[:3])
            or "steady cinematic master shot"
        )

        positive_prompt = (
            f"Cinematic {plan.genre} film shot, Act {frame.act} (tau={frame.narrative_time:.2f}), "
            f"{tension_mood}. Subjects: {anchor_text}. Camera & blocking: {blocking_text}."
        )
        negative_prompt = _negative_drift_prompt(frame)

        curr_char_ids = {t.character_id for t in frame.entity_tokens}
        carryover_ids = sorted(curr_char_ids & prev_char_ids)
        prev_char_ids = curr_char_ids

        cross_attention_bindings = {
            "mode": _BACKEND_CONFIGS[backend_key]["cross_attention_mode"],
            "entity_id_tokens": [
                {
                    "character_id": token.character_id,
                    "token_id": entity_token_ids[token.character_id],
                    "anchor_tag": f"<ent:{token.character_id}>",
                    "token_weight": round(0.6 + 0.4 * float(token.agency), 4),
                    "latent_vector": [float(v) for v in token.latent_state],
                }
                for token in frame.entity_tokens
            ],
            "relational_attention_bias": [
                {
                    "source_id": c.source_id,
                    "target_id": c.target_id,
                    "relationship": c.relationship,
                    "sign": int(c.sign),
                    "bias_weight": 0.35 if c.sign > 0 else -0.35,
                }
                for c in frame.spatial_constraints
            ],
            "continuity_carryover_ids": carryover_ids,
        }

        shots.append(
            {
                "shot_index": shot_idx,
                "scene_index": int(frame.scene_index),
                "narrative_time": float(frame.narrative_time),
                "act": int(frame.act),
                "scene_tension": float(frame.scene_tension),
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "character_anchors": character_anchors,
                "blocking_directives": blocking_directives,
                "cross_attention_bindings": cross_attention_bindings,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "backend": backend_key,
        "pipeline_config": dict(_BACKEND_CONFIGS[backend_key]),
        "imdb_title_id": plan.imdb_title_id,
        "title": plan.title,
        "genre": plan.genre,
        "coherence_score": float(plan.coherence_score),
        "global_entity_registry": entity_registry,
        "shots": shots,
    }


def _act_for_tau(tau: float) -> int:
    if tau < 0.25:
        return 1
    if tau < 0.75:
        return 2
    return 3


def perturb_scene_shuffle(
    film: FilmGraphSequence,
    rng: np.random.Generator,
) -> FilmGraphSequence:
    """Return a continuity-broken copy of a film with randomly shuffled scenes."""
    num_scenes = len(film.scenes)
    if num_scenes < 2:
        return film

    perm = rng.permutation(num_scenes)
    if np.array_equal(perm, np.arange(num_scenes)):
        perm = np.roll(perm, 1)

    shuffled_scenes: list[SceneGraph] = []
    for new_idx, old_idx in enumerate(perm.tolist()):
        orig = film.scenes[old_idx]
        tau = new_idx / max(num_scenes - 1, 1)
        shuffled_scenes.append(
            SceneGraph(
                scene_index=new_idx,
                narrative_time=tau,
                act=_act_for_tau(tau),
                nodes=list(orig.nodes),
                edges=list(orig.edges),
                scene_tension=orig.scene_tension,
            )
        )

    return FilmGraphSequence(
        imdb_title_id=f"{film.imdb_title_id}_shuffled",
        title=f"{film.title} [Shuffled]",
        genre=film.genre,
        rating=film.rating,
        scenes=shuffled_scenes,
    )


def perturb_act23_edge_sign_flip(
    film: FilmGraphSequence,
    rng: np.random.Generator,
    flip_prob: float = 0.75,
) -> FilmGraphSequence:
    """Return a continuity-broken copy of a film with Act-II/III edge signs randomly flipped."""
    flipped_scenes: list[SceneGraph] = []
    flipped_any = False

    for scene in film.scenes:
        if scene.act >= 2 and scene.edges:
            new_edges: list[RelationshipEdge] = []
            for edge in scene.edges:
                if float(rng.random()) < flip_prob:
                    flipped_any = True
                    new_edges.append(
                        RelationshipEdge(
                            source_id=edge.source_id,
                            target_id=edge.target_id,
                            edge_type=edge.edge_type,
                            sign=-edge.sign,
                            intensity=edge.intensity,
                            power_asymmetry=edge.power_asymmetry,
                        )
                    )
                else:
                    new_edges.append(edge)
            flipped_scenes.append(
                SceneGraph(
                    scene_index=scene.scene_index,
                    narrative_time=scene.narrative_time,
                    act=scene.act,
                    nodes=list(scene.nodes),
                    edges=new_edges,
                    scene_tension=scene.scene_tension,
                )
            )
        else:
            flipped_scenes.append(scene)

    # Guarantee at least one flip in Act II/III when edges exist
    if not flipped_any:
        for idx, scene in enumerate(flipped_scenes):
            if scene.act >= 2 and scene.edges:
                first = scene.edges[0]
                replaced = [
                    RelationshipEdge(
                        source_id=first.source_id,
                        target_id=first.target_id,
                        edge_type=first.edge_type,
                        sign=-first.sign,
                        intensity=first.intensity,
                        power_asymmetry=first.power_asymmetry,
                    ),
                    *scene.edges[1:],
                ]
                flipped_scenes[idx] = SceneGraph(
                    scene_index=scene.scene_index,
                    narrative_time=scene.narrative_time,
                    act=scene.act,
                    nodes=list(scene.nodes),
                    edges=replaced,
                    scene_tension=scene.scene_tension,
                )
                break

    return FilmGraphSequence(
        imdb_title_id=f"{film.imdb_title_id}_flipped",
        title=f"{film.title} [Act23Flipped]",
        genre=film.genre,
        rating=film.rating,
        scenes=flipped_scenes,
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _paired_ttest_two_sided(coherent: np.ndarray, perturbed: np.ndarray) -> tuple[float, float]:
    """Compute exact paired Student-t statistic and two-sided p-value using stdlib math."""
    diffs = coherent - perturbed
    n = int(diffs.size)
    if n < 2:
        return 0.0, 1.0
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1))
    if std_d <= 1e-15:
        if abs(mean_d) <= 1e-15:
            return 0.0, 1.0
        return (math.copysign(1e6, mean_d), 0.0)
    t_stat = mean_d / (std_d / math.sqrt(n))
    df = float(n - 1)
    x = df / (df + t_stat * t_stat)
    p_value = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    return float(t_stat), float(min(max(p_value, 0.0), 1.0))


def _compute_auroc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U statistic)."""
    if positive_scores.size == 0 or negative_scores.size == 0:
        return 0.5
    gt = positive_scores[:, None] > negative_scores[None, :]
    eq = positive_scores[:, None] == negative_scores[None, :]
    return float(np.mean(gt.astype(np.float64) + 0.5 * eq.astype(np.float64)))


def _summarize_comparison(coherent: np.ndarray, perturbed: np.ndarray) -> dict[str, float]:
    t_stat, p_val = _paired_ttest_two_sided(coherent, perturbed)
    auroc = _compute_auroc(coherent, perturbed)
    coh_mean = float(np.mean(coherent))
    pert_mean = float(np.mean(perturbed))
    return {
        "perturbed_mean": round(pert_mean, 6),
        "perturbed_std": round(float(np.std(perturbed, ddof=1)) if perturbed.size > 1 else 0.0, 6),
        "separation_margin": round(coh_mean - pert_mean, 6),
        "auroc": round(auroc, 6),
        "paired_t_stat": round(t_stat, 6),
        "p_value": float(f"{p_val:.6e}"),
        "rejection_rate": round(float(np.mean(coherent > perturbed)), 6),
    }


def benchmark_narrative_critic(
    films: Sequence[FilmGraphSequence],
    model: NarrativeCriticModel,
    seed: int = 42,
    *,
    flip_prob: float = 0.75,
) -> dict[str, Any]:
    """Benchmark Narrative Critic C(G) on coherent films vs. continuity-broken perturbations.

    Compares coherent films against:
    1. ``scene_shuffle``: random permutation of scene order along narrative time.
    2. ``act23_edge_sign_flip``: random sign inversion of Act-II/III interpersonal edges.
    3. ``combined``: per-film average of both continuity-broken perturbations.
    """
    if len(films) < 2:
        raise ValueError("benchmark_narrative_critic requires at least 2 films")

    rng = np.random.default_rng(seed)
    coherent_scores = np.array(
        [float(model.score_narrative_coherence(film)) for film in films],
        dtype=np.float64,
    )
    shuffled_scores = np.array(
        [
            float(model.score_narrative_coherence(perturb_scene_shuffle(film, rng)))
            for film in films
        ],
        dtype=np.float64,
    )
    flipped_scores = np.array(
        [
            float(
                model.score_narrative_coherence(
                    perturb_act23_edge_sign_flip(film, rng, flip_prob=flip_prob)
                )
            )
            for film in films
        ],
        dtype=np.float64,
    )
    combined_perturbed = 0.5 * (shuffled_scores + flipped_scores)

    return {
        "schema_version": SCHEMA_VERSION,
        "num_films": len(films),
        "seed": seed,
        "flip_prob": flip_prob,
        "coherent_mean": round(float(np.mean(coherent_scores)), 6),
        "coherent_std": round(float(np.std(coherent_scores, ddof=1)), 6),
        "perturbations": {
            "scene_shuffle": _summarize_comparison(coherent_scores, shuffled_scores),
            "act23_edge_sign_flip": _summarize_comparison(coherent_scores, flipped_scores),
        },
        "combined": _summarize_comparison(coherent_scores, combined_perturbed),
    }
