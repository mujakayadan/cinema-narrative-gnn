"""Quantitative multi-shot consistency evaluation for paired baseline vs. conditioned renders.

Metrics (all CPU, numpy + PIL only):
* ``identity_palette_consistency``: for every pair of shots sharing a recurring character,
  mean of (a) cosine similarity of normalized HSV histograms and (b) cosine similarity of a
  mean-centered 8x8 perceptual patch-colour descriptor.
* ``spatial_compliance``: per shot, compare left/right visual-weight balance and RMS luminance
  contrast against the targets implied by the ``RelationalSpatialConstraint`` sign
  (adversarial -> asymmetric (|balance| >= ~0.2, side-agnostic), high contrast; cooperative -> balanced, softer).

Input is a ``manifest.json`` written by ``render_multishot_demo.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HSV_BINS = (8, 4, 4)
PATCH_GRID = 8
ADVERSARIAL_BALANCE = 0.20
COOPERATIVE_BALANCE = 0.0
ADVERSARIAL_CONTRAST = 0.22
COOPERATIVE_CONTRAST = 0.08
ARMS = ("baseline", "conditioned")


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    arr = np.asarray(image, dtype=np.float64)
    return arr / 255.0 if arr.max() > 1.0 else arr


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def hsv_histogram(image: Image.Image | np.ndarray) -> np.ndarray:
    """Normalized (sum=1) joint HSV histogram, flattened."""
    pil = image if isinstance(image, Image.Image) else Image.fromarray(
        (np.clip(_as_rgb_array(image), 0, 1) * 255).astype(np.uint8)
    )
    hsv = np.asarray(pil.convert("RGB").convert("HSV"), dtype=np.float64) / 255.0
    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3), bins=HSV_BINS, range=((0, 1), (0, 1), (0, 1))
    )
    total = hist.sum()
    return (hist / total).ravel() if total > 0 else hist.ravel()


def patch_descriptor(image: Image.Image | np.ndarray, grid: int = PATCH_GRID) -> np.ndarray:
    """Mean-centered per-patch mean colour on a ``grid x grid`` layout."""
    rgb = _as_rgb_array(image)
    h, w, _ = rgb.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    feats = np.zeros((grid, grid, 3))
    for i in range(grid):
        for j in range(grid):
            feats[i, j] = rgb[ys[i] : ys[i + 1], xs[j] : xs[j + 1]].reshape(-1, 3).mean(axis=0)
    vec = feats.ravel()
    return vec - vec.mean()


def pair_similarity(img_a: Image.Image | np.ndarray, img_b: Image.Image | np.ndarray) -> dict[str, float]:
    hist = _cosine(hsv_histogram(img_a), hsv_histogram(img_b))
    patch = _cosine(patch_descriptor(img_a), patch_descriptor(img_b))
    # patch cosine is in [-1, 1]; map to [0, 1] so the combined score is bounded
    patch01 = 0.5 * (patch + 1.0)
    return {"hsv_hist_cosine": hist, "patch_cosine": patch01, "combined": 0.5 * (hist + patch01)}


def identity_palette_consistency(
    images: list[Image.Image | np.ndarray], shot_characters: list[list[str]]
) -> dict[str, Any]:
    """Mean similarity over all shot pairs sharing >= 1 character, plus per-character means."""
    if len(images) != len(shot_characters):
        raise ValueError("images and shot_characters must have the same length")
    per_char: dict[str, list[float]] = {}
    hist_vals: list[float] = []
    patch_vals: list[float] = []
    combined: list[float] = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            shared = sorted(set(shot_characters[i]) & set(shot_characters[j]))
            if not shared:
                continue
            sim = pair_similarity(images[i], images[j])
            hist_vals.append(sim["hsv_hist_cosine"])
            patch_vals.append(sim["patch_cosine"])
            combined.append(sim["combined"])
            for cid in shared:
                per_char.setdefault(cid, []).append(sim["combined"])
    mean = lambda v: float(np.mean(v)) if v else 0.0  # noqa: E731
    return {
        "num_pairs": len(combined),
        "hsv_hist_cosine": mean(hist_vals),
        "patch_cosine": mean(patch_vals),
        "identity_palette_consistency": mean(combined),
        "per_character": {k: mean(v) for k, v in sorted(per_char.items())},
    }


def composition_stats(image: Image.Image | np.ndarray) -> dict[str, float]:
    """Left/right visual-weight balance in [-1, 1] (+ = left heavier) and RMS luminance contrast."""
    rgb = _as_rgb_array(image)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gy, gx = np.gradient(lum)
    saliency = np.hypot(gx, gy) + np.abs(lum - lum.mean())
    half = lum.shape[1] // 2
    left, right = float(saliency[:, :half].sum()), float(saliency[:, half:].sum())
    total = left + right
    balance = (left - right) / total if total > 1e-12 else 0.0
    return {"lr_balance": float(balance), "rms_contrast": float(lum.std())}


def spatial_compliance_shot(
    image: Image.Image | np.ndarray, constraints: list[dict[str, Any]]
) -> float | None:
    """Score in [0, 1]; ``None`` when the shot has no spatial constraint."""
    if not constraints:
        return None
    stats = composition_stats(image)
    c = constraints[0]
    adversarial = int(c["sign"]) < 0
    if adversarial:
        # adversarial framing: asymmetric (either side) weight and high contrast
        target_bal, target_con = ADVERSARIAL_BALANCE, ADVERSARIAL_CONTRAST
    else:
        target_bal, target_con = COOPERATIVE_BALANCE, COOPERATIVE_CONTRAST
    bal_score = max(0.0, 1.0 - abs(abs(stats["lr_balance"]) - target_bal) / 0.4)
    con_score = max(0.0, 1.0 - abs(stats["rms_contrast"] - target_con) / max(target_con, 1e-6))
    return float(0.5 * (bal_score + con_score))


def evaluate_arm(
    images: list[Image.Image | np.ndarray], shots: list[dict[str, Any]]
) -> dict[str, Any]:
    chars = [list(s["characters"]) for s in shots]
    ident = identity_palette_consistency(images, chars)
    per_shot = [spatial_compliance_shot(im, s["constraints"]) for im, s in zip(images, shots)]
    valid = [v for v in per_shot if v is not None]
    return {
        **ident,
        "spatial_compliance": float(np.mean(valid)) if valid else 0.0,
        "spatial_compliance_per_shot": [None if v is None else round(v, 4) for v in per_shot],
    }


def paired_comparison(per_film: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for film, arms in per_film.items():
        for metric in ("identity_palette_consistency", "hsv_hist_cosine", "patch_cosine", "spatial_compliance"):
            b, c = arms["baseline"][metric], arms["conditioned"][metric]
            rows.append(
                {"film": film, "metric": metric, "baseline": round(b, 4),
                 "conditioned": round(c, 4), "delta": round(c - b, 4)}
            )
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    head = f"{'film':<28}{'metric':<32}{'baseline':>10}{'conditioned':>13}{'delta':>9}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['film']:<28}{r['metric']:<32}{r['baseline']:>10.4f}{r['conditioned']:>13.4f}{r['delta']:>+9.4f}"
        )
    return "\n".join(lines)


def render_contact_sheet(
    per_film_images: dict[str, dict[str, list[Image.Image]]],
    path: str | Path,
    title: str = "Baseline vs NarrativeGraph-conditioned multi-shot keyframes",
    metrics: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Write a contact sheet: one row per (film, arm), one column per shot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(f, a) for f in per_film_images for a in ARMS]
    ncols = max(len(per_film_images[f][a]) for f, a in rows)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(1.9 * ncols + 1.2, 1.9 * len(rows) + 0.8), squeeze=False)
    for r, (film, arm) in enumerate(rows):
        for c in range(ncols):
            ax = axes[r][c]
            ax.axis("off")
            imgs = per_film_images[film][arm]
            if c < len(imgs):
                ax.imshow(imgs[c])
                if r == 0:
                    ax.set_title(f"shot {c}", fontsize=7)
        label = f"{film}\n{arm}"
        if metrics and film in metrics:
            m = metrics[film][arm]
            label += f"\nID {m['identity_palette_consistency']:.2f} | SP {m['spatial_compliance']:.2f}"
        axes[r][0].text(-0.06, 0.5, label, transform=axes[r][0].transAxes, ha="right", va="center", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.subplots_adjust(left=0.2, right=0.995, top=0.9, bottom=0.01, wspace=0.03, hspace=0.05)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def load_manifest_images(manifest_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, list[Image.Image]]]]:
    manifest = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    images: dict[str, dict[str, list[Image.Image]]] = {}
    for film in manifest["films"]:
        images[film["name"]] = {
            arm: [Image.open(manifest_dir / p).convert("RGB") for p in film["images"][arm]]
            for arm in ARMS
        }
    return manifest, images


def evaluate_manifest(manifest_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, list[Image.Image]]]]:
    manifest, images = load_manifest_images(manifest_dir)
    per_film: dict[str, dict[str, Any]] = {}
    for film in manifest["films"]:
        per_film[film["name"]] = {
            arm: evaluate_arm(images[film["name"]][arm], film["shots"]) for arm in ARMS
        }
    rows = paired_comparison(per_film)
    agg = {}
    for arm in ARMS:
        for metric in ("identity_palette_consistency", "spatial_compliance"):
            agg[f"{arm}_{metric}"] = round(float(np.mean([per_film[f][arm][metric] for f in per_film])), 4)
    summary = {
        "backend": manifest["backend"],
        "render_mode": manifest["render_mode"],
        "note": manifest.get("note", ""),
        "seed": manifest.get("seed"),
        "per_film": per_film,
        "paired_comparison": rows,
        "aggregate": agg,
    }
    return summary, images


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest-dir", type=Path, required=True, help="Directory with manifest.json from render_multishot_demo.py")
    p.add_argument("--summary-json", type=Path, default=Path("paper/figures/video_eval_summary.json"))
    p.add_argument("--figure", type=Path, default=Path("paper/figures/multishot_comparison.png"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary, images = evaluate_manifest(args.manifest_dir)
    render_contact_sheet(images, args.figure, metrics=summary["per_film"])
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(format_table(summary["paired_comparison"]))
    print(f"\nwrote {args.summary_json} and {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
