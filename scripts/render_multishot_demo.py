"""Render paired baseline vs. NarrativeGraph-conditioned multi-shot keyframes/clips.

Backends: ``dry-run`` (deterministic synthetic-proxy renderer, CPU only), ``sdxl-turbo``,
``ltx-video`` and ``wan2.1`` (diffusers; fp16/bf16 + ``enable_model_cpu_offload()`` for 12 GB GPUs).

Both arms use identical seeds per shot. The *baseline* arm sees only a plain scene prompt;
the *conditioned* arm sees the compiled ``EntityMemoryToken`` wardrobe/identity anchors and
``RelationalSpatialConstraint`` blocking (left/right placement + framing) from
``compile_multishot_video_prompts``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluate_video_clips as ev  # noqa: E402
from cinema_narrative_gnn.conditioning_adapter import compile_multishot_video_prompts  # noqa: E402
from cinema_narrative_gnn.video_conditioning import (  # noqa: E402
    EntityMemoryToken,
    RelationalSpatialConstraint,
    VideoConditioningFrame,
    VideoConditioningPlan,
)

BACKENDS = ("dry-run", "sdxl-turbo", "ltx-video", "wan2.1")
_COMPILER_BACKEND = {"dry-run": "diffusers", "sdxl-turbo": "diffusers", "ltx-video": "ltx-video", "wan2.1": "wan2.1"}

# Fixed wardrobe per character slot: (text descriptor, RGB used by the synthetic renderer)
WARDROBE = [
    ("man in a crimson trench coat", (200, 30, 40)),
    ("woman in a teal jacket", (20, 150, 160)),
    ("older man in a mustard cardigan", (210, 170, 40)),
    ("young woman in a violet hoodie", (130, 60, 190)),
]


def _tok(cid: str, arch: str, val: float, ag: float) -> EntityMemoryToken:
    return EntityMemoryToken(character_id=cid, archetype=arch, valence=val, agency=ag,
                             latent_state=[round(val, 2), round(ag, 2), 0.1, -0.1])


def _con(src: str, tgt: str, rel: str, sign: int, directive: str) -> RelationalSpatialConstraint:
    return RelationalSpatialConstraint(source_id=src, target_id=tgt, relationship=rel, sign=sign,
                                       framing_directive=directive)


def _frame(i: int, n: int, tension: float, tokens, constraints) -> VideoConditioningFrame:
    tau = i / max(n - 1, 1)
    act = 1 if tau < 0.25 else (2 if tau < 0.75 else 3)
    return VideoConditioningFrame(scene_index=i, narrative_time=tau, act=act, scene_tension=tension,
                                  entity_tokens=tokens, spatial_constraints=constraints)


def sample_plans() -> dict[str, VideoConditioningPlan]:
    """Thriller betrayal and Tragedy mentor-handoff sample films (6 shots each)."""
    coop = "warm_two_shot_shared_frame"
    betray = "split_focus_asymmetric_over_shoulder"
    oppose = "shot_reverse_shot_high_contrast_opposition"
    mentor = "elevated_two_shot_mentor_foreground"
    a, b = "char_alex", "char_blake"
    thriller = [
        _frame(0, 6, 0.2, [_tok(a, "protagonist", 0.5, 0.7), _tok(b, "ally", 0.6, 0.5)], [_con(a, b, "ally", 1, coop)]),
        _frame(1, 6, 0.35, [_tok(a, "protagonist", 0.4, 0.7), _tok(b, "ally", 0.5, 0.5)], [_con(a, b, "ally", 1, coop)]),
        _frame(2, 6, 0.55, [_tok(a, "protagonist", 0.1, 0.6), _tok(b, "ally", -0.2, 0.7)], [_con(a, b, "deception", -1, betray)]),
        _frame(3, 6, 0.75, [_tok(a, "protagonist", -0.4, 0.6), _tok(b, "antagonist", -0.6, 0.9)], [_con(a, b, "deception", -1, betray)]),
        _frame(4, 6, 0.9, [_tok(a, "protagonist", -0.5, 0.8), _tok(b, "antagonist", -0.7, 0.9)], [_con(a, b, "rival", -1, oppose)]),
        _frame(5, 6, 0.6, [_tok(a, "protagonist", -0.2, 0.8), _tok(b, "antagonist", -0.4, 0.5)], [_con(a, b, "rival", -1, oppose)]),
    ]
    m, p = "char_mentor", "char_protege"
    tragedy = [
        _frame(0, 6, 0.2, [_tok(m, "mentor", 0.6, 0.8), _tok(p, "protagonist", 0.5, 0.4)], [_con(m, p, "mentor", 1, mentor)]),
        _frame(1, 6, 0.3, [_tok(m, "mentor", 0.5, 0.8), _tok(p, "protagonist", 0.5, 0.5)], [_con(m, p, "mentor", 1, coop)]),
        _frame(2, 6, 0.5, [_tok(m, "mentor", 0.2, 0.6), _tok(p, "protagonist", 0.3, 0.6)], [_con(m, p, "mentor", 1, mentor)]),
        _frame(3, 6, 0.8, [_tok(m, "mentor", -0.4, 0.3), _tok(p, "protagonist", -0.3, 0.7)], [_con(m, p, "rival", -1, oppose)]),
        _frame(4, 6, 0.85, [_tok(m, "mentor", -0.6, 0.2), _tok(p, "protagonist", -0.5, 0.8)], [_con(m, p, "rival", -1, betray)]),
        _frame(5, 6, 0.5, [_tok(m, "mentor", -0.3, 0.2), _tok(p, "protagonist", -0.2, 0.9)], [_con(p, m, "kinship", 1, coop)]),
    ]
    return {
        "thriller_betrayal": VideoConditioningPlan("tt_demo_thriller", "Thriller Betrayal Demo", "thriller", 0.8, thriller),
        "tragedy_mentor_handoff": VideoConditioningPlan("tt_demo_tragedy", "Tragedy Mentor Handoff Demo", "tragedy", 0.8, tragedy),
    }


def wardrobe_map(plan: VideoConditioningPlan) -> dict[str, tuple[str, tuple[int, int, int]]]:
    ids: list[str] = []
    for f in plan.frames:
        for t in f.entity_tokens:
            if t.character_id not in ids:
                ids.append(t.character_id)
    return {cid: WARDROBE[i % len(WARDROBE)] for i, cid in enumerate(ids)}


def build_prompt_pairs(plan: VideoConditioningPlan, backend: str = "diffusers") -> list[dict[str, Any]]:
    """Pair a plain baseline scene prompt with a graph-conditioned prompt for every shot."""
    compiled = compile_multishot_video_prompts(plan, backend=_COMPILER_BACKEND.get(backend, backend))
    wardrobe = wardrobe_map(plan)
    pairs = []
    for shot, frame in zip(compiled["shots"], plan.frames):
        chars = [t.character_id for t in frame.entity_tokens]
        constraints = [dict(d) for d in shot["blocking_directives"]]
        baseline = f"A {plan.genre.lower()} film scene, act {frame.act}, two people in a room."
        mood = shot["positive_prompt"].split("Subjects:")[0].split("tau=")[-1].split("), ", 1)[-1].strip(" .")
        placement = ""
        if constraints:
            c = constraints[0]
            placement = (
                f"{wardrobe[c['source_id']][0]} on the left, {wardrobe[c['target_id']][0]} on the right, "
                f"{c['camera_instruction'].split(' linking ')[0]}, "
                f"{'tense hostile' if c['sign'] < 0 else 'warm cooperative'} mood"
            )
        else:
            placement = ", ".join(wardrobe[c][0] for c in chars)
        conditioned = f"A {plan.genre.lower()} film scene, act {frame.act}, {mood}. {placement}."
        pairs.append({
            "shot_index": shot["shot_index"],
            "characters": chars,
            "constraints": constraints,
            "baseline_prompt": baseline,
            "conditioned_prompt": conditioned,
            "compiled_positive_prompt": shot["positive_prompt"],
            "negative_prompt": shot["negative_prompt"],
        })
    return pairs


# ----------------------------------------------------------------------------- dry-run renderer
def _seed_for(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def synth_render(pair: dict[str, Any], arm: str, wardrobe: dict, seed: int, size: int = 160) -> Image.Image:
    """Deterministic synthetic-proxy keyframe (NOT a generative model output)."""
    rng = np.random.default_rng(_seed_for(seed, pair["shot_index"], arm, pair["baseline_prompt"]))
    cons = pair["constraints"]
    adversarial = bool(cons) and cons[0]["sign"] < 0
    chars = pair["characters"]
    if arm == "conditioned":
        bg = (14, 14, 22) if adversarial else (108, 92, 80)
        bg = tuple(int(np.clip(v + rng.integers(-3, 4), 0, 255)) for v in bg)
        colors = [wardrobe[c][1] for c in chars]
        src_first = not cons or cons[0]["source_id"] == chars[0]
        order = chars if src_first else chars[::-1]
        xs = [0.28, 0.72][: len(order)]
        scales = [1.35, 0.85] if adversarial else [1.0, 1.0]
        colors = [wardrobe[c][1] for c in order]
        jit = lambda col: tuple(int(np.clip(v + rng.integers(-4, 5), 0, 255)) for v in col)  # noqa: E731
        figs = [(x, s, jit(col)) for x, s, col in zip(xs, scales, colors)]
        if adversarial:  # strong lighting contrast: bright figures on a near-black set
            figs = [(x, s, tuple(min(255, int(v * 1.25)) for v in col)) for x, s, col in figs]
    else:
        base = int(rng.integers(30, 200))
        bg = tuple(int(np.clip(base + rng.integers(-40, 41), 0, 255)) for _ in range(3))
        figs = [
            (float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.7, 1.3)), tuple(int(v) for v in rng.integers(20, 235, 3)))
            for _ in chars
        ]
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    for x, s, col in figs:
        cx, bw = x * size, 0.20 * size * s
        top = size * (0.78 - 0.45 * s)
        d.rectangle([cx - bw, top + 0.12 * size * s, cx + bw, size * 0.95], fill=col)
        d.ellipse([cx - bw * 0.55, top - 0.02 * size, cx + bw * 0.55, top + 0.2 * size * s], fill=tuple(min(255, v + 40) for v in col))
    return img


# --------------------------------------------------------------------------- diffusers backends
def _torch_dtype(torch, name: str):
    return torch.bfloat16 if name == "bf16" else torch.float16


def render_diffusers(backend: str, pairs: list[dict[str, Any]], seed: int, dtype: str, size: int,
                     steps: int, out_dir: Path, tag: str, save_video: bool) -> dict[str, list[Image.Image]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for diffusers backends; use --backend dry-run on CPU")
    dt = _torch_dtype(torch, dtype)
    if backend == "sdxl-turbo":
        from diffusers import AutoPipelineForText2Image

        pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=dt, variant="fp16")
    elif backend == "ltx-video":
        from diffusers import LTXPipeline

        pipe = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=dt)
    elif backend == "wan2.1":
        from diffusers import WanPipeline

        pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=dt)
    else:
        raise ValueError(backend)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    out: dict[str, list[Image.Image]] = {"baseline": [], "conditioned": []}
    for pair in pairs:
        for arm in ("baseline", "conditioned"):
            gen = torch.Generator("cpu").manual_seed(seed + pair["shot_index"])  # identical seed per arm
            prompt = pair[f"{arm}_prompt"]
            if backend == "sdxl-turbo":
                img = pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
                           height=size, width=size, generator=gen).images[0]
            else:
                kw: dict[str, Any] = dict(prompt=prompt, num_inference_steps=steps, generator=gen,
                                          height=320 if backend == "ltx-video" else 272,
                                          width=512 if backend == "ltx-video" else 480,
                                          num_frames=25 if backend == "ltx-video" else 17)
                if arm == "conditioned":
                    kw["negative_prompt"] = pair["negative_prompt"]
                frames = pipe(**kw).frames[0]
                img = frames[len(frames) // 2]
                if not isinstance(img, Image.Image):
                    img = Image.fromarray((np.clip(np.asarray(img), 0, 1) * 255).astype(np.uint8))
                if save_video:
                    from diffusers.utils import export_to_video

                    export_to_video(frames, str(out_dir / f"{tag}_{arm}_shot{pair['shot_index']:02d}.mp4"), fps=8)
            out[arm].append(img.convert("RGB"))
    del pipe
    torch.cuda.empty_cache()
    return out


def render_all(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    films = []
    for name, plan in sample_plans().items():
        pairs = build_prompt_pairs(plan, args.backend)
        wardrobe = wardrobe_map(plan)
        if args.backend == "dry-run":
            imgs = {arm: [synth_render(p, arm, wardrobe, args.seed) for p in pairs] for arm in ev.ARMS}
        else:
            imgs = render_diffusers(args.backend, pairs, args.seed, args.dtype, args.size, args.steps,
                                    out_dir, name, args.save_video)
        paths: dict[str, list[str]] = {}
        for arm in ev.ARMS:
            paths[arm] = []
            for p, im in zip(pairs, imgs[arm]):
                rel = f"{name}/{arm}/shot_{p['shot_index']:02d}.png"
                (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                im.save(out_dir / rel)
                paths[arm].append(rel)
        films.append({"name": name, "title": plan.title, "genre": plan.genre, "shots": pairs, "images": paths})
    note = (
        "SYNTHETIC PROXY: deterministic procedural keyframes, not generative-model output; "
        "conditioned arm obeys the directives by construction (metric sanity check only)."
        if args.backend == "dry-run"
        else f"Real {args.backend} keyframes, identical seed per shot for both arms."
    )
    manifest = {"backend": args.backend,
                "render_mode": "synthetic-proxy" if args.backend == "dry-run" else "diffusers",
                "dtype": args.dtype, "seed": args.seed, "note": note, "films": films}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", choices=BACKENDS, default="dry-run")
    p.add_argument("--dry-run", action="store_true", help="Alias for --backend dry-run")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/multishot_demo"))
    p.add_argument("--summary-json", type=Path, default=Path("paper/figures/video_eval_summary.json"))
    p.add_argument("--figure", type=Path, default=Path("paper/figures/multishot_comparison.png"))
    p.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--size", type=int, default=512, help="sdxl-turbo square resolution")
    p.add_argument("--steps", type=int, default=2, help="denoising steps (sdxl-turbo: 1-4; video: ~20)")
    p.add_argument("--save-video", action="store_true", help="also export per-shot mp4 (video backends)")
    p.add_argument("--no-eval", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        args.backend = "dry-run"
    out_dir = render_all(args)
    print(f"rendered {args.backend} keyframes -> {out_dir}")
    if args.no_eval:
        return 0
    return ev.main(["--manifest-dir", str(out_dir), "--summary-json", str(args.summary_json),
                    "--figure", str(args.figure)])


if __name__ == "__main__":
    raise SystemExit(main())
