"""Unit tests for aims_ruler signal core, cut masking, refusal gates, and VLM locking."""

from __future__ import annotations

import json

import numpy as np
import pytest

from types import SimpleNamespace

from aims_ruler.extract import _dist2d_px
from aims_ruler.kinematics import (
    AIMS_REGIONS,
    analyze_clip_traces,
    compare_kinematic_profiles,
    sanitize_and_analyze_region,
    select_peak_windows,
)
from aims_ruler import vlm as _vlm_mod
from aims_ruler.vlm import (
    _extract_json_object,
    assert_cloud_egress_safe,
    validate_vlm_output,
)

_REAL_TRUSTED_EGRESS_DEVS = _vlm_mod._trusted_egress_devs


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

    for reg, seed in (
        ("item_1_facial_expression", 10),
        ("item_2_lips_perioral", 11),
        ("item_3_jaw", 12),
    ):
        base_regs[reg] = _aperiodic_bursts(n, fps, seed=seed, scale=1.5)
        post_regs[reg] = _aperiodic_bursts(n, fps, seed=seed, scale=0.3)
        null_regs[reg] = _aperiodic_bursts(n, fps, seed=seed, scale=1.45)

    b = analyze_clip_traces(base_regs, fps=fps)
    p = analyze_clip_traces(post_regs, fps=fps)
    u = analyze_clip_traces(null_regs, fps=fps)

    imp = compare_kinematic_profiles(b, p)
    assert imp["ok"] is True
    assert imp["composite_delta_pct"] < -40.0
    assert "raw_sum_delta_pct" in imp

    near_null = compare_kinematic_profiles(b, u)
    assert near_null["ok"] is True
    assert abs(near_null["composite_delta_pct"]) < 15.0


def test_paired_comparator_refuses_below_min_shared_regions():
    fps = 30.0
    n = 300
    a = _empty_regions(n)
    b = _empty_regions(n)
    a["item_7_trunk_neck"] = _aperiodic_bursts(n, fps, seed=1)
    b["item_7_trunk_neck"] = _aperiodic_bursts(n, fps, seed=2)
    comp = compare_kinematic_profiles(
        analyze_clip_traces(a, fps=fps),
        analyze_clip_traces(b, fps=fps),
    )
    assert comp["ok"] is False
    assert "insufficient anatomical overlap" in comp["refusal_reason"]


def test_long_contiguous_nan_dropout_masked_from_velocity():
    fps = 30.0
    n = 450  # 15s total; 3.0s gap (20%) is under MAX_GAP_FRACTION=0.30
    rng = np.random.default_rng(42)
    trace = rng.normal(0.0, 0.001, size=n)
    # Offset baseline across a 3s dropout: linear interpolation would create a fake ramp.
    trace[180:270] = np.nan
    trace[270:] += 0.5
    res, _ = sanitize_and_analyze_region("item_2_lips_perioral", trace, fps=fps)
    assert res.status == "ok"
    assert res.activity_index is not None and res.activity_index < 0.12
    assert res.burst_rate_per_min is not None and res.burst_rate_per_min < 15.0


def test_extract_json_object_skips_echoed_prompt_json():
    stdout = (
        'Stage-1 JSON: {"regions": {"item_1": "ok"}}\n'
        'Response:\n'
        + json.dumps(
            {
                "exam_context": "rest",
                "region_observations": {"item_2_lips_perioral": "brief puckering"},
                "voluntary_movement_confounds": ["none"],
                "differential_considerations": ["choreoathetoid"],
            }
        )
    )
    parsed = _extract_json_object(stdout)
    assert parsed["exam_context"] == "rest"
    assert parsed["region_observations"]["item_2_lips_perioral"] == "brief puckering"


@pytest.fixture(autouse=True)
def _hermetic_trusted_devs(tmp_path, monkeypatch):
    import os
    from aims_ruler import vlm

    devs = {os.stat("/").st_dev, tmp_path.stat().st_dev}
    monkeypatch.setattr(vlm, "_trusted_egress_devs", lambda: set(devs))


def test_cloud_egress_airlock_blocks_protected_volume_and_symlinks(tmp_path):
    with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
        assert_cloud_egress_safe("/Volumes/Clinical Media/patient_clip.mp4")

    safe_file = tmp_path / "public_clip.mp4"
    safe_file.write_bytes(b"")
    assert_cloud_egress_safe(str(safe_file))

    link = tmp_path / "innocent_name.mp4"
    link.symlink_to("/Volumes/Clinical Media/hidden.mp4")
    with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
        assert_cloud_egress_safe(str(link))


def test_cloud_egress_airlock_allowlists_named_public_volume(tmp_path, monkeypatch):
    monkeypatch.setenv("AIMS_RULER_PUBLIC_VOLUMES", "Public Research Clips")
    assert_cloud_egress_safe("/Volumes/Public Research Clips/trial_clip.mp4")

    # Symlink from an allowlisted volume to an unallowlisted volume must still block.
    link = tmp_path / "escape_link.mp4"
    link.symlink_to("/Volumes/Private Clinic/secret.mp4")
    with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
        assert_cloud_egress_safe(str(link))

    monkeypatch.delenv("AIMS_RULER_PUBLIC_VOLUMES", raising=False)
    with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
        assert_cloud_egress_safe("/Volumes/Public Research Clips/trial_clip.mp4")


def test_cloud_egress_airlock_blocks_sparsebundle_and_allows_root_boot_symlink(tmp_path, monkeypatch):
    from pathlib import Path
    from aims_ruler import vlm

    with pytest.raises(RuntimeError, match="disk-image container"):
        assert_cloud_egress_safe(str(tmp_path / "Vault.sparsebundle" / "clip.mp4"))

    # Non-existent leaf under an untrusted mount device must block via ancestor stat.
    parent = tmp_path / "protected_mount"
    parent.mkdir()
    monkeypatch.setattr(vlm, "_trusted_egress_devs", lambda: set())
    with pytest.raises(RuntimeError, match="protected PHI volume"):
        assert_cloud_egress_safe(str(parent / "missing_dir" / "new_clip.mp4"))

    # Boot-volume symlink (/Volumes/Macintosh HD -> /) must remain allowed for non-/Volumes files.
    monkeypatch.setattr(vlm, "_trusted_egress_devs", lambda: {tmp_path.stat().st_dev})
    boot_link = Path("/Volumes/Macintosh HD")
    if boot_link.is_symlink() and boot_link.resolve(strict=False) == Path("/"):
        safe_file = tmp_path / "boot_ok.mp4"
        safe_file.write_bytes(b"")
        via_boot = Path("/Volumes/Macintosh HD") / str(safe_file).lstrip("/")
        assert_cloud_egress_safe(str(via_boot))


def test_cloud_egress_airlock_blocks_protocol_uris_and_firmlink_aliases():
    for bad in (
        "file:///Volumes/Clinical Media/patient.mp4",
        "concat:/Volumes/Clinical Media/patient.mp4",
        "subfile,,start,0,end,100,,:/Volumes/Clinical Media/patient.mp4",
        "/System/Volumes/Data/Volumes/Clinical Media/patient.mp4",
    ):
        with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
            assert_cloud_egress_safe(bad)


def test_trusted_egress_devs_excludes_non_mount_volumes_entries(tmp_path, monkeypatch):
    import os

    # Test the real unmocked host function (not the autouse fixture lambda).
    monkeypatch.delenv("AIMS_RULER_PUBLIC_VOLUMES", raising=False)
    monkeypatch.setenv("TMPDIR", "/nonexistent_encrypted_tmpdir_canary")
    devs = _REAL_TRUSTED_EGRESS_DEVS()
    assert os.stat("/").st_dev in devs
    assert os.stat(os.path.expanduser("~")).st_dev in devs
    if os.path.exists("/tmp"):
        assert os.stat("/tmp").st_dev in devs


def test_airlock_blocks_playlists_containers_nul_bytes_and_allows_colon_filename(tmp_path):
    class BytesPath:
        def __fspath__(self):
            return b"/tmp/clip.mp4"

    for bad in (
        str(tmp_path / "list.ffconcat"),
        str(tmp_path / "stream.m3u8"),
        str(tmp_path / "enc.hc" / "clip.mp4"),
        str(tmp_path / "bad\x00clip.mp4"),
        BytesPath(),
    ):
        with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
            assert_cloud_egress_safe(bad)

    colon_file = tmp_path / "exam-12:30.mp4"
    colon_file.write_bytes(b"")
    assert_cloud_egress_safe(str(colon_file))


def test_airlock_accepts_full_volumes_path_in_allowlist(monkeypatch):
    monkeypatch.setenv("AIMS_RULER_PUBLIC_VOLUMES", "/Volumes/Public Research Clips")
    assert_cloud_egress_safe("/Volumes/Public Research Clips/clip.mp4")
    assert_cloud_egress_safe("/System/Volumes/Data/Volumes/Public Research Clips/clip.mp4")
    with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
        assert_cloud_egress_safe("/Volumes/Other Drive/clip.mp4")


def test_welch_psd_anchor_cap_preserves_coverage_when_one_long_run_under_50pct():
    from aims_ruler.kinematics import _compute_spectral_metrics

    fps = 30.0
    lengths = [300, 150] + [55] * 9
    parts = [0.08 * np.sin(2 * np.pi * 5.0 * (np.arange(L) / fps)) for L in lengths]
    peak_freq, _, _, flag, band = _compute_spectral_metrics(parts, fps)
    assert band == (2.0, 12.0)
    assert abs(peak_freq - 5.0) <= 0.4
    assert flag is True


def test_face_roi_fraction_and_tracking_mode_warning_exposed(monkeypatch, capsys):
    import sys
    import analyze_aims
    from aims_ruler import extract as ex

    n = 300
    fake_ext = ex.ExtractedClip(
        fps=30.0,
        total_frames=n,
        width=640,
        height=480,
        cut_indices=[],
        region_traces={
            r: (np.zeros(n) if r in AIMS_REGIONS[:3] else np.full(n, np.nan))
            for r in AIMS_REGIONS
        },
        face_roi_fraction=0.42,
    )
    monkeypatch.setattr(ex, "extract_clip_traces", lambda path: fake_ext)
    monkeypatch.setattr(sys, "argv", ["analyze_aims.py", "dummy.mp4", "--json"])
    assert analyze_aims.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["face_roi_fraction"] == 0.42

    clip = analyze_clip_traces(fake_ext.region_traces, fps=30.0)
    warn_comp = compare_kinematic_profiles(
        clip, clip, baseline_face_roi_fraction=0.05, followup_face_roi_fraction=0.60
    )
    assert warn_comp["tracking_mode_warning"] is not None
    ok_comp = compare_kinematic_profiles(
        clip, clip, baseline_face_roi_fraction=0.10, followup_face_roi_fraction=0.20
    )
    assert ok_comp["tracking_mode_warning"] is None


def test_llama_mtmd_refuses_cross_device_pixel_copy_when_symlink_fails(tmp_path, monkeypatch):
    from pathlib import Path
    from aims_ruler import vlm

    comma_dir = tmp_path / "clips, 2026"
    comma_dir.mkdir()
    img = comma_dir / "sheet.jpg"
    img.write_bytes(b"jpg")

    copy_called = {"called": False}
    monkeypatch.setattr(vlm.shutil, "which", lambda name: "/usr/local/bin/llama-mtmd-cli")
    monkeypatch.setattr(
        vlm, "_resolve_local_preset", lambda name: (Path("/m.gguf"), Path("/mm.gguf"))
    )

    def fail_symlink(self, target):
        raise OSError("symlinks disabled")

    def fake_copy2(src, dst):
        copy_called["called"] = True

    real_stat = Path.stat
    img_resolved = img.resolve()

    def fake_stat(self, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        dev = 1001 if self == img_resolved else 2002
        return SimpleNamespace(st_dev=dev, st_mode=st.st_mode, st_size=st.st_size)

    monkeypatch.setattr(Path, "symlink_to", fail_symlink)
    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(vlm.shutil, "copy2", fake_copy2)
    with pytest.raises(RuntimeError, match="refusing to copy pixels off source volume"):
        vlm._run_llama_mtmd("local-qwen3-vl", "prompt", [str(img)])
    assert copy_called["called"] is False


def test_cli_gemini_exits_2_before_extract_on_protected_path(monkeypatch):
    import sys
    import analyze_aims
    import compare_pair
    from aims_ruler import extract as ex

    called = {"extract": False}

    def boom(path):
        called["extract"] = True
        raise AssertionError("extract_clip_traces must never run before airlock")

    monkeypatch.setattr(ex, "extract_clip_traces", boom)
    monkeypatch.setattr(
        sys, "argv", ["analyze_aims.py", "/Volumes/Clinical Media/pt.mp4", "--vlm", "gemini"]
    )
    assert analyze_aims.main() == 2
    assert called["extract"] is False

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_pair.py",
            "--baseline",
            "/Volumes/Clinical Media/pt.mp4",
            "--followup",
            "safe.mp4",
            "--vlm",
            "gemini",
        ],
    )
    assert compare_pair.main() == 2
    assert called["extract"] is False

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_pair.py",
            "--baseline",
            "safe.mp4",
            "--followup",
            "file:///Volumes/Clinical Media/pt.mp4",
            "--vlm",
            "gemini",
        ],
    )
    assert compare_pair.main() == 2
    assert called["extract"] is False


def test_welch_psd_sub64_multi_cut_preserves_resolution():
    from aims_ruler.kinematics import _compute_spectral_metrics

    fps = 20.0
    t1 = np.arange(56) / fps
    t2 = np.arange(18) / fps
    parts = [
        0.08 * np.sin(2 * np.pi * 5.0 * t1),
        0.08 * np.sin(2 * np.pi * 5.0 * t1),
        0.08 * np.sin(2 * np.pi * 5.0 * t2),
    ]
    peak_freq, _, _, flag, band = _compute_spectral_metrics(parts, fps)
    assert band == (2.0, 9.0)
    assert abs(peak_freq - 5.0) <= 0.4
    assert flag is True


def test_tongue_proxy_all_nan_reports_unsupported_blendshape_reason():
    n = 300
    t_res, _ = sanitize_and_analyze_region("item_4_tongue_proxy", np.full(n, np.nan), fps=30.0)
    l_res, _ = sanitize_and_analyze_region("item_6_lower_extremities", np.full(n, np.nan), fps=30.0)
    assert t_res.status == "not_visible"
    assert "52-blendshape" in (t_res.reason or "")
    assert l_res.status == "not_visible"
    assert l_res.reason == "region not detected in active frames"


def test_welch_psd_short_tail_run_preserves_long_run_resolution_and_effective_band():
    fps = 20.0
    n = 240  # 12s @ 20 fps
    t = np.arange(n) / fps
    trace = 0.08 * np.sin(2 * np.pi * 5.0 * t)
    # Cut at frame 198 leaves a short ~40-frame tail run (min_run=40).
    res, _ = sanitize_and_analyze_region("item_5_upper_extremities", trace, fps=fps, cut_indices=[198])
    assert res.status == "ok"
    assert res.rhythmic_tremor_flag is True
    assert res.peak_frequency_hz is not None
    assert abs(res.peak_frequency_hz - 5.0) <= 0.35
    assert res.effective_tremor_band_hz == (2.0, 9.0)


def test_llama_mtmd_stages_comma_paths_safely(tmp_path, monkeypatch):
    from pathlib import Path
    from aims_ruler import vlm

    comma_dir = tmp_path / "clips, 2026"
    comma_dir.mkdir()
    img = comma_dir / "sheet.jpg,1"
    img.write_bytes(b"jpg")

    captured = {}
    monkeypatch.setattr(vlm.tempfile, "gettempdir", lambda: str(comma_dir))
    monkeypatch.setattr(vlm.shutil, "which", lambda name: "/usr/local/bin/llama-mtmd-cli")
    monkeypatch.setattr(
        vlm, "_resolve_local_preset", lambda name: (Path("/m.gguf"), Path("/mm.gguf"))
    )

    def fake_run(cmd, capture_output, text, timeout, check):
        idx = cmd.index("--image")
        captured["image_arg"] = cmd[idx + 1]
        captured["exists"] = Path(cmd[idx + 1]).exists()
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(vlm.subprocess, "run", fake_run)
    vlm._run_llama_mtmd("local-qwen3-vl", "prompt", [str(img)])
    assert "," not in captured["image_arg"]
    assert captured["image_arg"].endswith(".jpg")
    assert captured["exists"] is True


def test_cli_quiescent_clip_populates_skipped_vlm_observer(monkeypatch, capsys):
    import sys
    import analyze_aims
    from aims_ruler import extract as ex

    n = 300
    fake_ext = ex.ExtractedClip(
        fps=30.0,
        total_frames=n,
        width=640,
        height=480,
        cut_indices=[],
        region_traces={
            r: (np.zeros(n) if r == "item_2_lips_perioral" else np.full(n, np.nan))
            for r in AIMS_REGIONS
        },
    )
    monkeypatch.setattr(ex, "extract_clip_traces", lambda path: fake_ext)
    monkeypatch.setattr(
        sys, "argv", ["analyze_aims.py", "dummy.mp4", "--vlm", "local-qwen3-vl", "--json"]
    )
    rc = analyze_aims.main()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["vlm_observer"]["ok"] is False
    assert out["vlm_observer"]["skipped"] is True


def test_redteam_p0_missing_tongue_is_nan():
    from aims_ruler import extract as ex

    pt = SimpleNamespace(x=0.5, y=0.5, visibility=1.0, presence=1.0)
    mesh = [pt] * 478
    mesh[33] = SimpleNamespace(x=0.4, y=0.5, visibility=1.0, presence=1.0)
    cats = [
        SimpleNamespace(category_name=k, score=0.0)
        for grp in ("facial", "lips", "jaw")
        for k in ex._FACE_BLENDSHAPES[grp]
    ]
    _, _, _, tongue = ex._extract_face_metrics(cats, mesh, 640.0, 480.0)
    assert np.isnan(tongue)


def test_redteam_p0_stationary_sides_of_gap_zero_motion():
    x = np.zeros(300)
    x[120:140] = np.nan
    x[140:] = 1.0
    r, energy = sanitize_and_analyze_region("item_2_lips_perioral", x, 30.0)
    assert r.status == "ok"
    assert r.activity_index == 0.0
    assert r.burst_rate_per_min == 0.0
    assert r.rhythmic_tremor_flag is False
    assert np.max(np.abs(energy)) < 1e-8


def test_redteam_p0_damped_geometric_mean_no_inversion():
    fps = 30.0
    n = 300
    b = analyze_clip_traces({r: np.zeros(n) for r in AIMS_REGIONS[:5]}, fps=fps)
    f = analyze_clip_traces({r: np.zeros(n) for r in AIMS_REGIONS[:5]}, fps=fps)
    for r in AIMS_REGIONS[:4]:
        b.regions[r].activity_index = 0.40
        f.regions[r].activity_index = 0.10  # -75% improvement
    b.regions[AIMS_REGIONS[4]].activity_index = 0.002
    f.regions[AIMS_REGIONS[4]].activity_index = 0.06  # noise blip on quiet region
    comp = compare_kinematic_profiles(b, f)
    assert comp["ok"] is True
    assert comp["composite_delta_pct"] < -30.0


def test_redteam_p0_fps_mismatch_refused():
    n = 300
    a = analyze_clip_traces({r: np.zeros(n) for r in AIMS_REGIONS[:3]}, fps=30.0)
    b = analyze_clip_traces({r: np.zeros(n) for r in AIMS_REGIONS[:3]}, fps=20.0)
    comp = compare_kinematic_profiles(a, b)
    assert comp["ok"] is False
    assert "frame rate mismatch" in comp["refusal_reason"]


def test_redteam_p0_rejects_echoed_template_placeholders():
    regs = _empty_regions(300)
    regs["item_2_lips_perioral"] = _aperiodic_bursts(300, 30.0, seed=5)
    clip = analyze_clip_traces(regs, fps=30.0)
    template_json = json.dumps(
        {
            "exam_context": "<choose one: rest | talking | unclear>",
            "region_observations": {"item_2_lips_perioral": "<specific visual finding with timestamps, or not_visible>"},
            "voluntary_movement_confounds": ["<concrete speech, posture shift, or transition observed>"],
            "differential_considerations": ["<phenomenology-based differentials only>"],
        }
    )
    with pytest.raises(ValueError):
        validate_vlm_output(template_json, clip)


def test_redteam_p0_gemini_requires_source_paths_and_header_key(tmp_path, monkeypatch):
    from aims_ruler import vlm

    regs = _empty_regions(300)
    regs["item_2_lips_perioral"] = np.zeros(300)
    clip = analyze_clip_traces(regs, fps=30.0)
    img = tmp_path / "sheet.jpg"
    img.write_bytes(b"jpg")
    with pytest.raises(RuntimeError, match="explicit source_paths provenance"):
        vlm.run_vlm_observer("gemini", clip, [str(img)])

    monkeypatch.setattr(vlm, "_get_gemini_api_key", lambda: "synthetic-test-key")

    def intercept(req, timeout):
        assert "synthetic-test-key" not in req.full_url
        assert req.get_header("X-goog-api-key") == "synthetic-test-key"
        raise RuntimeError("intercepted")

    monkeypatch.setattr(vlm.urllib.request, "urlopen", intercept)
    with pytest.raises(RuntimeError, match="intercepted"):
        vlm._run_gemini("test", [str(img)])


def test_redteam_p0_gemini_airlock_blocks_string_and_empty_generator_source_paths(tmp_path):
    from aims_ruler import vlm

    regs = _empty_regions(300)
    regs["item_2_lips_perioral"] = np.zeros(300)
    clip = analyze_clip_traces(regs, fps=30.0)
    img = tmp_path / "sheet.jpg"
    img.write_bytes(b"jpg")

    with pytest.raises(RuntimeError, match="PHI cloud-egress airlock"):
        vlm.run_vlm_observer(
            "gemini", clip, [str(img)], source_paths="/Volumes/Clinical Media/patient.mp4"
        )
    with pytest.raises(RuntimeError, match="explicit source_paths provenance"):
        vlm.run_vlm_observer("gemini", clip, [str(img)], source_paths=(p for p in ()))


def test_redteam_p0_partial_contact_sheet_uniform_shape(tmp_path, monkeypatch):
    from aims_ruler import extract as ex

    class FakeCap:
        def __init__(self):
            self.i = 0

        def isOpened(self):
            return True

        def release(self):
            pass

        def get(self, key):
            return 30.0 if key == 1 else 20

        def set(self, key, idx):
            self.i = idx
            return True

        def read(self):
            if self.i in (0, 12):
                return False, None
            return True, np.ones((10, 10, 3), dtype=np.uint8)

    captured = []
    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _: FakeCap(),
        CAP_PROP_FPS=1,
        CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_POS_FRAMES=6,
        IMWRITE_JPEG_QUALITY=3,
        FONT_HERSHEY_SIMPLEX=4,
        LINE_AA=5,
        putText=lambda *args: None,
        resize=lambda x, size: x,
        imwrite=lambda p, g, args: (captured.append(g), True)[1],
    )
    monkeypatch.setattr(ex, "_VIDEO_DEPS", True)
    monkeypatch.setattr(ex, "cv2", fake_cv2, raising=False)
    fake_vid = tmp_path / "v.mp4"
    fake_vid.write_bytes(b"")
    ex.render_burst_contact_sheet(str(fake_vid), 0.0, 1.0, str(tmp_path / "s.jpg"), cols=4, rows=1, tile_max_dim=10)
    assert captured[0].shape == (34, 40, 3)


def test_redteam_p1_consistent_pose_joint_set():
    from aims_ruler import extract as ex

    pl = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    pl[11].x, pl[12].x = 0.3, 0.7
    pl[0].visibility = 0.1  # unchecked nose must yield NaN trunk
    pl[15].visibility = 0.1  # single wrist missing must yield NaN upper
    upper, lower, trunk = ex._pose_metrics(pl, 640.0, 480.0)
    assert np.isnan(upper)
    assert np.isnan(trunk)
    assert np.isfinite(lower)


def test_redteam_p1_adjacent_peak_windows_preserved():
    energy = np.zeros(180)
    energy[0] = 1.0
    energy[-1] = 2.0
    wins = select_peak_windows({"item_2_lips_perioral": energy}, fps=30.0, window_s=3.0, top_k=2)
    assert len(wins) == 2
    assert sorted(w.start_s for w in wins) == [0.0, 3.0]


def test_pixel_distance_aspect_ratio_invariant():
    # Identical physical 100px vertical mouth opening & 100px horizontal IOD
    # encoded in portrait (9:16) vs landscape (16:9) frames.
    p_w, p_h = 1080.0, 1920.0
    l_w, l_h = 1920.0, 1080.0

    def ratio(w: float, h: float) -> float:
        eye_l = SimpleNamespace(x=0.4, y=0.5)
        eye_r = SimpleNamespace(x=0.4 + 100.0 / w, y=0.5)
        lip_u = SimpleNamespace(x=0.5, y=0.5)
        lip_d = SimpleNamespace(x=0.5, y=0.5 + 100.0 / h)
        return _dist2d_px(lip_u, lip_d, w, h) / _dist2d_px(eye_l, eye_r, w, h)

    assert abs(ratio(p_w, p_h) - 1.0) < 1e-9
    assert abs(ratio(l_w, l_h) - 1.0) < 1e-9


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


def test_public_dir_allowlist_and_attestation_blocks_unapproved_trusted_dir(tmp_path, monkeypatch):
    from aims_ruler import vlm

    regs = _empty_regions(300)
    regs["item_2_lips_perioral"] = np.zeros(300)
    clip = analyze_clip_traces(regs, fps=30.0)
    unapproved = tmp_path / "Downloads"
    unapproved.mkdir()
    clip_file = unapproved / "clip.mp4"
    clip_file.write_bytes(b"")
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"jpg")

    monkeypatch.delenv("AIMS_RULER_PUBLIC_DIRS", raising=False)
    with pytest.raises(RuntimeError, match="--attest-public-non-phi"):
        vlm.run_vlm_observer("gemini", clip, [str(sheet)], source_paths=(str(clip_file),))

    with pytest.raises(RuntimeError, match="AIMS_RULER_PUBLIC_DIRS is empty"):
        vlm.run_vlm_observer(
            "gemini",
            clip,
            [str(sheet)],
            source_paths=(str(clip_file),),
            attested_public_non_phi=True,
        )

    approved = tmp_path / "public_clips"
    approved.mkdir()
    monkeypatch.setenv("AIMS_RULER_PUBLIC_DIRS", str(approved))
    with pytest.raises(RuntimeError, match="outside AIMS_RULER_PUBLIC_DIRS"):
        vlm.run_vlm_observer(
            "gemini",
            clip,
            [str(sheet)],
            source_paths=(str(clip_file),),
            attested_public_non_phi=True,
        )


def test_openai_vlm_auth_payload_and_egress(tmp_path, monkeypatch):
    from aims_ruler import vlm

    approved = tmp_path / "public_clips"
    approved.mkdir()
    clip_file = approved / "clip.mp4"
    clip_file.write_bytes(b"")
    sheet = approved / "sheet.jpg"
    sheet.write_bytes(b"jpg")
    monkeypatch.setenv("AIMS_RULER_PUBLIC_DIRS", str(approved))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-synthetic")
    monkeypatch.setattr(vlm, "OPENAI_MODEL", "gpt-4.1")

    regs = _empty_regions(300)
    regs["item_2_lips_perioral"] = _aperiodic_bursts(300, 30.0, seed=11)
    clip = analyze_clip_traces(regs, fps=30.0)

    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "exam_context": "rest",
                                    "region_observations": {"item_2_lips_perioral": "brief pucker"},
                                    "voluntary_movement_confounds": ["none"],
                                    "movement_confounds_and_mimics": ["habitual pursing"],
                                    "summary": "Brief lip pursing observed.",
                                }
                            )
                        }
                    }
                ]
            }
            return json.dumps(body).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResp()

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fake_urlopen)
    out = vlm.run_vlm_observer(
        "openai",
        clip,
        [str(sheet)],
        source_paths=(str(clip_file),),
        attested_public_non_phi=True,
    )
    assert out["ok"] is True
    assert out["backend"] == "openai (gpt-4.1)"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-synthetic"
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["payload"]["temperature"] == 0.1
    assert out["observation"]["movement_confounds_and_mimics"] == ["habitual pursing"]

    # Reasoning models omit temperature.
    monkeypatch.setattr(vlm, "OPENAI_MODEL", "o4-mini")
    vlm._run_openai("hello", [str(sheet)])
    assert "temperature" not in captured["payload"]


def test_movement_confounds_and_mimics_normalizes_legacy_key():
    regs = _empty_regions(300)
    regs["item_2_lips_perioral"] = _aperiodic_bursts(300, 30.0, seed=12)
    clip = analyze_clip_traces(regs, fps=30.0)
    legacy = json.dumps(
        {
            "exam_context": "rest",
            "region_observations": {"item_2_lips_perioral": "brief burst"},
            "voluntary_movement_confounds": ["speech"],
            "differential_considerations": ["legacy mimic entry"],
            "summary": "Brief burst observed.",
        }
    )
    out = validate_vlm_output(legacy, clip)
    assert out["movement_confounds_and_mimics"] == ["legacy mimic entry"]
    assert "differential_considerations" not in out
