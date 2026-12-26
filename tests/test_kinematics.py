"""Unit tests for aims_ruler signal core, cut masking, refusal gates, and VLM locking."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aims_ruler.kinematics import (
    AIMS_REGIONS,
    analyze_clip_traces,
    compare_kinematic_profiles,
    sanitize_and_analyze_region,
    select_peak_windows,
)
from aims_ruler.vlm import validate_vlm_output


def _empty_regions(n: int) -> dict[str, np.ndarray]:
    return {r: np.full(n, np.nan) for r in AIMS_REGIONS}


def _aperiodic_bursts(n: int, fps: float, seed: int = 42, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fps
    sig = rng.normal(0.0, 0.002, size=n)
    # Place irregular pulses at random intervals (non-rhythmic choreoathetoid proxy).
    centers = rng.uniform(1.0, (n / fps) - 1.0, size=14)
    for c in centers:
        amp = scale * rng.uniform(0.06, 0.22)
        width = rng.uniform(0.10, 0.35)
        sig += amp * np.exp(-0.5 * ((t - c) / width) ** 2)
    return sig


def test_stationary_baseline_low_activity_no_tremor_flag():
    fps = 30.0
    n = 300
    rng = np.random.default_rng(0)
    trace = rng.normal(0.0, 0.001, size=n)
    res, _ = sanitize_and_analyze_region("item_2_lips_perioral", trace, fps=fps)
    assert res.status == "ok"
    assert res.activity_index is not None and res.activity_index < 0.03
    assert res.rhythmic_tremor_flag is False


def test_irregular_choreoathetoid_bursts_not_flagged_as_tremor():
    fps = 30.0
    n = 450
    trace = _aperiodic_bursts(n, fps, seed=7, scale=1.0)
    res, _ = sanitize_and_analyze_region("item_2_lips_perioral", trace, fps=fps)
    assert res.status == "ok"
    assert res.activity_index is not None and res.activity_index > 0.2
    assert res.burst_rate_per_min is not None and res.burst_rate_per_min > 15.0
    assert res.rhythmic_tremor_flag is False


def test_sinusoidal_5hz_tremor_flagged():
    fps = 30.0
    n = 360
    t = np.arange(n) / fps
    trace = 0.08 * np.sin(2 * np.pi * 5.0 * t)
    res, _ = sanitize_and_analyze_region("item_5_upper_extremities", trace, fps=fps)
    assert res.status == "ok"
    assert res.rhythmic_tremor_flag is True
    assert res.peak_frequency_hz is not None
    assert abs(res.peak_frequency_hz - 5.0) <= 0.4


def test_hard_scene_cut_masked_prevents_fake_velocity_spike():
    fps = 30.0
    n = 360
    # Flat baseline before cut, flat shifted baseline after cut.
    trace = np.zeros(n)
    trace[180:] = 2.0
    unmasked, _ = sanitize_and_analyze_region(
        "item_3_jaw", trace, fps=fps, cut_indices=[]
    )
    masked, _ = sanitize_and_analyze_region(
        "item_3_jaw", trace, fps=fps, cut_indices=[180]
    )
    assert unmasked.activity_index is not None
    assert masked.activity_index is not None
    assert masked.activity_index < unmasked.activity_index * 0.05


def test_off_camera_region_returns_not_visible_never_zero():
    fps = 30.0
    n = 300
    regions = _empty_regions(n)
    regions["item_2_lips_perioral"] = _aperiodic_bursts(n, fps, seed=3)
    # Only 20% visible for lower extremities -> must refuse as not_visible.
    lower = np.full(n, np.nan)
    lower[:60] = 0.5
    regions["item_6_lower_extremities"] = lower

    clip = analyze_clip_traces(regions, fps=fps)
    assert clip.ok is True
    assert clip.regions["item_6_lower_extremities"].status == "not_visible"
    assert clip.regions["item_6_lower_extremities"].activity_index is None
    assert clip.regions["item_2_lips_perioral"].status == "ok"


def test_refuses_clip_shorter_than_5_seconds():
    fps = 30.0
    regions = _empty_regions(120)
    regions["item_2_lips_perioral"] = np.zeros(120)
    clip = analyze_clip_traces(regions, fps=fps)
    assert clip.ok is False
    assert "need >= 5s" in (clip.refusal_reason or "")


def test_refuses_low_fps_below_minimum():
    fps = 10.0
    regions = _empty_regions(100)
    regions["item_2_lips_perioral"] = np.zeros(100)
    clip = analyze_clip_traces(regions, fps=fps)
    assert clip.ok is False
    assert "frame rate" in (clip.refusal_reason or "")


def test_refuses_all_untracked_clip():
    regions = _empty_regions(300)
    clip = analyze_clip_traces(regions, fps=30.0)
    assert clip.ok is False
    assert "no valid landmark tracking" in (clip.refusal_reason or "")


def test_peak_window_selector_finds_burst_region():
    fps = 30.0
    n = 450
    e = np.zeros(n)
    # Strong activity strictly between 7.0s and 10.0s.
    e[210:300] = 10.0
    wins = select_peak_windows({"item_2_lips_perioral": e}, fps=fps, window_s=3.0, top_k=1)
    assert len(wins) == 1
    assert 6.0 <= wins[0].start_s <= 8.0
    assert wins[0].dominant_regions == ["item_2_lips_perioral"]


def test_paired_comparator_detects_improvement_and_near_null():
    fps = 30.0
    n = 450
    base_regs = _empty_regions(n)
    post_regs = _empty_regions(n)
    null_regs = _empty_regions(n)

    base_regs["item_2_lips_perioral"] = _aperiodic_bursts(n, fps, seed=11, scale=1.5)
    post_regs["item_2_lips_perioral"] = _aperiodic_bursts(n, fps, seed=11, scale=0.3)
    null_regs["item_2_lips_perioral"] = _aperiodic_bursts(n, fps, seed=11, scale=1.45)

    b = analyze_clip_traces(base_regs, fps=fps)
    p = analyze_clip_traces(post_regs, fps=fps)
    u = analyze_clip_traces(null_regs, fps=fps)

    imp = compare_kinematic_profiles(b, p)
    assert imp["ok"] is True
    assert imp["composite_delta_pct"] < -40.0

    near_null = compare_kinematic_profiles(b, u)
    assert near_null["ok"] is True
    assert abs(near_null["composite_delta_pct"]) < 15.0


def test_paired_comparator_refuses_zero_shared_regions():
    fps = 30.0
    n = 300
    a = _empty_regions(n)
    b = _empty_regions(n)
    a["item_2_lips_perioral"] = _aperiodic_bursts(n, fps, seed=1)
    b["item_6_lower_extremities"] = _aperiodic_bursts(n, fps, seed=2)
    comp = compare_kinematic_profiles(
        analyze_clip_traces(a, fps=fps),
        analyze_clip_traces(b, fps=fps),
    )
    assert comp["ok"] is False
    assert "zero mutually visible" in comp["refusal_reason"]


def test_vlm_validator_locks_not_visible_regions():
    fps = 30.0
    n = 300
    regs = _empty_regions(n)
    regs["item_2_lips_perioral"] = _aperiodic_bursts(n, fps, seed=5)
    clip = analyze_clip_traces(regs, fps=fps)

    raw = json.dumps(
        {
            "exam_context": "rest",
            "region_observations": {
                "item_2_lips_perioral": "brief lip pursing bursts observed",
                "item_6_lower_extremities": "severe foot tapping hallucinated",
            },
            "voluntary_movement_confounds": ["none"],
            "differential_considerations": ["choreoathetoid vs habit"],
            "summary": "Lip pursing bursts noted at rest.",
        }
    )
    out = validate_vlm_output(raw, clip)
    assert out["region_observations"]["item_2_lips_perioral"] == "brief lip pursing bursts observed"
    assert out["region_observations"]["item_6_lower_extremities"].startswith("not_visible")
    assert "not a medical device" in out["diagnostic_disclaimer"].lower()


def test_vlm_validator_strips_markdown_fences():
    fps = 30.0
    n = 300
    regs = _empty_regions(n)
    regs["item_3_jaw"] = _aperiodic_bursts(n, fps, seed=9)
    clip = analyze_clip_traces(regs, fps=fps)

    fenced = "```json\n" + json.dumps(
        {
            "exam_context": "mixed",
            "region_observations": {"item_3_jaw": "lateral jaw shift"},
            "voluntary_movement_confounds": ["speech"],
            "differential_considerations": ["bruxism vs dyskinesia"],
        }
    ) + "\n```"
    out = validate_vlm_output(fenced, clip)
    assert out["region_observations"]["item_3_jaw"] == "lateral jaw shift"
    with pytest.raises(ValueError):
        validate_vlm_output("not json at all", clip)
