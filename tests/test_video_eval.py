"""CPU-safe deterministic tests for multi-shot render pairing and video evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import evaluate_video_clips as ev  # noqa: E402
import render_multishot_demo as rd  # noqa: E402


def test_prompt_pairing_baseline_plain_vs_conditioned_anchored():
    for plan in rd.sample_plans().values():
        pairs = rd.build_prompt_pairs(plan, "dry-run")
        assert len(pairs) == len(plan.frames)
        wardrobe = rd.wardrobe_map(plan)
        for pair in pairs:
            assert "<ent:" not in pair["baseline_prompt"]
            assert all(desc not in pair["baseline_prompt"] for desc, _ in wardrobe.values())
            assert pair["baseline_prompt"] != pair["conditioned_prompt"]
            src = pair["constraints"][0]["source_id"]
            tgt = pair["constraints"][0]["target_id"]
            assert wardrobe[src][0] in pair["conditioned_prompt"]
            assert wardrobe[tgt][0] in pair["conditioned_prompt"]
            assert "on the left" in pair["conditioned_prompt"]
            assert "<ent:" in pair["compiled_positive_prompt"]


def test_prompt_pairing_is_deterministic():
    plan = rd.sample_plans()["thriller_betrayal"]
    assert rd.build_prompt_pairs(plan, "ltx-video") == rd.build_prompt_pairs(plan, "ltx-video")


def test_histogram_normalized_and_identical_images_score_one():
    img = rd.synth_render(
        rd.build_prompt_pairs(rd.sample_plans()["thriller_betrayal"])[0], "conditioned",
        rd.wardrobe_map(rd.sample_plans()["thriller_betrayal"]), seed=1,
    )
    assert ev.hsv_histogram(img).sum() == pytest.approx(1.0)
    sim = ev.pair_similarity(img, img)
    assert sim["hsv_hist_cosine"] == pytest.approx(1.0)
    assert sim["combined"] == pytest.approx(1.0)


def test_palette_consistency_distinguishes_stable_from_drifting():
    red = Image.new("RGB", (64, 64), (200, 30, 30))
    blue = Image.new("RGB", (64, 64), (30, 30, 200))
    chars = [["a"], ["a"]]
    same = ev.identity_palette_consistency([red, red.copy()], chars)
    diff = ev.identity_palette_consistency([red, blue], chars)
    assert same["identity_palette_consistency"] > diff["identity_palette_consistency"]
    assert same["num_pairs"] == 1
    assert ev.identity_palette_consistency([red, blue], [["a"], ["b"]])["num_pairs"] == 0


def test_spatial_compliance_left_heavy_high_contrast_adversarial():
    arr = np.full((64, 64, 3), 10, dtype=np.uint8)
    arr[10:60, 4:30] = 250  # bright block on the left
    stats = ev.composition_stats(arr)
    assert stats["lr_balance"] > 0.2
    adv = [{"sign": -1}]
    coop = [{"sign": 1}]
    assert ev.spatial_compliance_shot(arr, adv) > ev.spatial_compliance_shot(arr, coop)
    assert ev.spatial_compliance_shot(arr, []) is None


def test_conditioned_proxy_beats_baseline_on_both_metrics():
    plan = rd.sample_plans()["thriller_betrayal"]
    pairs = rd.build_prompt_pairs(plan)
    w = rd.wardrobe_map(plan)
    res = {}
    for arm in ev.ARMS:
        imgs = [rd.synth_render(p, arm, w, seed=7) for p in pairs]
        res[arm] = ev.evaluate_arm(imgs, pairs)
    assert res["conditioned"]["identity_palette_consistency"] > res["baseline"]["identity_palette_consistency"]
    assert res["conditioned"]["spatial_compliance"] > res["baseline"]["spatial_compliance"]


def test_synth_render_deterministic():
    plan = rd.sample_plans()["tragedy_mentor_handoff"]
    p = rd.build_prompt_pairs(plan)[3]
    w = rd.wardrobe_map(plan)
    a = np.asarray(rd.synth_render(p, "baseline", w, 3))
    b = np.asarray(rd.synth_render(p, "baseline", w, 3))
    assert np.array_equal(a, b)


def test_contact_sheet_rendering(tmp_path):
    imgs = {"film": {arm: [Image.new("RGB", (32, 32), (i * 40, 50, 90)) for i in range(4)] for arm in ev.ARMS}}
    out = ev.render_contact_sheet(imgs, tmp_path / "sheet.png")
    assert out.exists() and out.stat().st_size > 1000
    assert Image.open(out).size[0] > 100


def test_dry_run_cli_end_to_end(tmp_path, capsys):
    summary = tmp_path / "summary.json"
    fig = tmp_path / "fig.png"
    rc = rd.main(["--dry-run", "--output-dir", str(tmp_path / "r"),
                  "--summary-json", str(summary), "--figure", str(fig)])
    assert rc == 0 and fig.exists()
    data = json.loads(summary.read_text())
    assert data["render_mode"] == "synthetic-proxy"
    assert set(data["per_film"]) == {"thriller_betrayal", "tragedy_mentor_handoff"}
    agg = data["aggregate"]
    assert agg["conditioned_identity_palette_consistency"] > agg["baseline_identity_palette_consistency"]
    assert agg["conditioned_spatial_compliance"] > agg["baseline_spatial_compliance"]
    assert "baseline" in capsys.readouterr().out

    # second run reproduces identical metrics
    summary2 = tmp_path / "summary2.json"
    rd.main(["--dry-run", "--output-dir", str(tmp_path / "r2"),
             "--summary-json", str(summary2), "--figure", str(tmp_path / "f2.png")])
    assert json.loads(summary2.read_text())["aggregate"] == agg
