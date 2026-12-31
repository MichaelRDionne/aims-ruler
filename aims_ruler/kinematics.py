"""Pure NumPy/SciPy multi-region movement kinematics and QC refusal gates.

Tracks the seven AIMS anatomical movement domains (Items 1-7) using scale-
normalized landmark/blendshape displacement traces. Enforces explicit refusal
and visibility gates:
  - Off-camera or heavily occluded regions are reported as ``not_visible``,
    never coerced to 0.0.
  - Hard camera cuts mask velocity/first-difference spikes around cut frames.
  - Rhythmic tremor (3.5-12 Hz narrowband peak above a 1/f background fit with
    low spectral entropy) is flagged separately from irregular dyskinesia.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy import signal as sp_signal

AIMS_REGIONS: tuple[str, ...] = (
    "item_1_facial_expression",
    "item_2_lips_perioral",
    "item_3_jaw",
    "item_4_tongue_proxy",
    "item_5_upper_extremities",
    "item_6_lower_extremities",
    "item_7_trunk_neck",
)

REGION_NOTES: dict[str, str] = {
    "item_4_tongue_proxy": (
        "external protrusion proxy only; intraoral resting vermicular movement "
        "requires direct open-mouth exam"
    ),
}

MIN_VALID_SECONDS = 5.0
MIN_FPS = 20.0
MAX_GAP_FRACTION = 0.30
CUT_MASK_HALF_WIDTH = 2
HIGHPASS_HZ = 0.5
BAND_TOP_CAP_HZ = 12.0
TREMOR_CHECK_BAND_HZ = (2.0, 12.0)
TREMOR_FLAG_BAND_HZ = (3.5, 12.0)
TREMOR_MIN_PROMINENCE = 4.0
TREMOR_MAX_ENTROPY = 0.68
BURST_MAD_SIGMA = 2.5
BURST_REFRACTORY_SEC = 0.25
BURST_ABS_FLOOR = 0.015


@dataclass
class RegionResult:
    region: str
    status: str  # "ok" | "not_visible" | "insufficient"
    reason: str | None = None
    tracked_fraction: float = 0.0
    rms_velocity: float | None = None
    p95_excursion: float | None = None
    burst_rate_per_min: float | None = None
    activity_index: float | None = None
    peak_frequency_hz: float | None = None
    peak_prominence_ratio: float | None = None
    spectral_entropy: float | None = None
    effective_tremor_band_hz: tuple[float, float] | None = None
    rhythmic_tremor_flag: bool = False
    note: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class PeakWindow:
    start_s: float
    end_s: float
    score: float
    dominant_regions: list[str]

    def to_dict(self) -> dict:
        return {
            "start_s": round(self.start_s, 2),
            "end_s": round(self.end_s, 2),
            "score": round(self.score, 3),
            "dominant_regions": self.dominant_regions,
        }


@dataclass
class ClipAnalysis:
    ok: bool
    refusal_reason: str | None
    fps: float
    total_frames: int
    active_start_frame: int
    active_end_frame: int
    active_duration_s: float
    cut_indices: list[int]
    regions: dict[str, RegionResult]
    peak_windows: list[PeakWindow] = field(default_factory=list)
    diagnostic_disclaimer: str = (
        "Experimental movement quantification only. Not a medical device; "
        "no standalone diagnostic claims. Tardive dyskinesia diagnosis requires "
        "dopamine-receptor blocking agent exposure history and clinician "
        "differential exclusion."
    )

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "refusal_reason": self.refusal_reason,
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "active_start_frame": self.active_start_frame,
            "active_end_frame": self.active_end_frame,
            "active_duration_s": round(self.active_duration_s, 2),
            "n_scene_cuts": len(self.cut_indices),
            "cut_indices": self.cut_indices,
            "visible_regions": [
                k for k, r in self.regions.items() if r.status == "ok"
            ],
            "not_visible_regions": [
                k for k, r in self.regions.items() if r.status == "not_visible"
            ],
            "rhythmic_tremor_flags": [
                k for k, r in self.regions.items() if r.rhythmic_tremor_flag
            ],
            "regions": {k: r.to_dict() for k, r in self.regions.items()},
            "peak_windows": [w.to_dict() for w in self.peak_windows],
            "diagnostic_disclaimer": self.diagnostic_disclaimer,
        }


def trim_untracked_ends(
    region_traces: Mapping[str, np.ndarray],
) -> tuple[int, int]:
    """Return ``(start, end)`` slice bounds trimming leading/trailing all-NaN frames."""
    if not region_traces:
        return (0, 0)
    lengths = [np.asarray(v).size for v in region_traces.values()]
    n = min(lengths) if lengths else 0
    if n == 0:
        return (0, 0)
    any_valid = np.zeros(n, dtype=bool)
    for v in region_traces.values():
        arr = np.asarray(v, dtype=float)[:n]
        any_valid |= ~np.isnan(arr)
    idx = np.flatnonzero(any_valid)
    if idx.size == 0:
        return (0, 0)
    return int(idx[0]), int(idx[-1]) + 1


def build_cut_mask(n_frames: int, cut_indices: Sequence[int], half_width: int = CUT_MASK_HALF_WIDTH) -> np.ndarray:
    """Boolean mask True for frames contaminated by a nearby scene cut."""
    mask = np.zeros(n_frames, dtype=bool)
    for c in cut_indices:
        lo = max(0, int(c) - half_width)
        hi = min(n_frames, int(c) + half_width + 1)
        if lo < hi:
            mask[lo:hi] = True
    return mask


def _interpolate_gaps(trace: np.ndarray) -> tuple[np.ndarray, float]:
    arr = np.asarray(trace, dtype=float)
    nan_mask = np.isnan(arr)
    gap_fraction = float(nan_mask.mean()) if arr.size else 1.0
    if 0 < nan_mask.sum() < arr.size:
        idx = np.arange(arr.size)
        filled = arr.copy()
        filled[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], arr[~nan_mask])
        return filled, gap_fraction
    return arr.copy(), gap_fraction


def _valid_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(lo), int(hi)) for lo, hi in zip(edges[::2], edges[1::2])]


def _long_gap_mask(
    raw_trace: np.ndarray, fps: float, max_interp_sec: float = 0.5
) -> np.ndarray:
    """Boolean mask True for frames inside contiguous NaN gaps > max_interp_sec."""
    arr = np.asarray(raw_trace, dtype=float)
    mask = np.zeros(arr.size, dtype=bool)
    for i, j in _valid_runs(~np.isfinite(arr)):
        if (j - i) > max_interp_sec * fps:
            mask[max(0, i - 1) : min(arr.size, j + 1)] = True
    return mask


def _clean_filtered_runs(
    arr: np.ndarray, fps: float, cut_indices: Sequence[int]
) -> list[tuple[slice, np.ndarray]]:
    """Zero-center and bandpass each clean contiguous interval independently."""
    blocked = build_cut_mask(arr.size, cut_indices) | _long_gap_mask(arr, fps)
    min_run = max(32, int(np.ceil(2.0 * fps)))
    runs: list[tuple[slice, np.ndarray]] = []
    for lo, hi in _valid_runs(~blocked):
        known = np.flatnonzero(np.isfinite(arr[lo:hi]))
        if not known.size:
            continue
        a = lo + int(known[0])
        b = lo + int(known[-1]) + 1
        if (b - a) < min_run:
            continue
        part, _ = _interpolate_gaps(arr[a:b])
        part = part - float(np.median(part))
        runs.append((slice(a, b), _bandpass(part, fps)))
    return runs


def _bandpass(trace: np.ndarray, fps: float) -> np.ndarray:
    nyquist = fps / 2.0
    top = min(BAND_TOP_CAP_HZ, nyquist * 0.9)
    low = HIGHPASS_HZ
    if top <= low or trace.size < 18:
        return trace - np.median(trace)
    sos = sp_signal.butter(3, [low, top], btype="bandpass", fs=fps, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), trace.size - 1)
    return sp_signal.sosfiltfilt(sos, trace, padlen=padlen)


def _compute_spectral_metrics(
    parts: Sequence[np.ndarray], fps: float
) -> tuple[float, float, float, bool, tuple[float, float] | None]:
    """Return (peak_freq_hz, prominence_ratio, spectral_entropy, rhythmic_tremor_flag, effective_band_hz)."""
    nyquist = fps / 2.0
    low, hi = TREMOR_CHECK_BAND_HZ[0], min(TREMOR_CHECK_BAND_HZ[1], nyquist * 0.9)
    if hi <= low or not parts:
        return 0.0, 0.0, 1.0, False, None

    effective_band = (round(float(low), 2), round(float(hi), 2))
    max_len = max(len(p) for p in parts)
    if max_len < 16:
        return 0.0, 0.0, 1.0, False, effective_band

    target_nperseg = max(int(round(fps * 2)), 64)
    eligible = [p for p in parts if len(p) >= target_nperseg]
    total_len = sum(len(p) for p in parts)
    if eligible and sum(len(p) for p in eligible) >= 0.5 * total_len:
        selected = eligible
        nperseg = target_nperseg
    else:
        anchor_len = min(max_len, target_nperseg)
        floor_len = max(16, int(round(anchor_len * 0.75)))
        selected = [p for p in parts if len(p) >= floor_len]
        nperseg = min(target_nperseg, min(len(p) for p in selected))

    powers = []
    weights = []
    freqs = None
    for part in selected:
        freqs, p_seg = sp_signal.welch(part, fs=fps, nperseg=nperseg)
        powers.append(p_seg)
        weights.append(float(len(part)))
    psd = np.average(powers, axis=0, weights=weights)
    in_band = (freqs >= low) & (freqs <= hi)
    if int(in_band.sum()) < 4:
        return 0.0, 0.0, 1.0, False, effective_band

    band_freqs = freqs[in_band]
    band_psd = psd[in_band]
    total_power = float(np.sum(band_psd))
    if total_power <= 1e-24:
        return 0.0, 0.0, 1.0, False, effective_band

    p = band_psd / total_power
    entropy = float(-np.sum(p * np.log(p + 1e-24)) / np.log(len(p)))

    peak_idx = int(np.argmax(band_psd))
    peak_freq = float(band_freqs[peak_idx])

    # 1/f^n background fit in log-log space excluding peak +/- 1 bin (same anti-drift
    # safeguard as tremor-ruler).
    fit_mask = np.ones(band_freqs.size, dtype=bool)
    fit_mask[max(0, peak_idx - 1) : peak_idx + 2] = False
    if int(fit_mask.sum()) >= 3:
        coeffs = np.polyfit(
            np.log(band_freqs[fit_mask]),
            np.log(band_psd[fit_mask] + 1e-24),
            1,
        )
        background = float(np.exp(np.polyval(coeffs, np.log(band_freqs[peak_idx]))))
    else:
        background = float(np.median(band_psd))

    prominence = float(band_psd[peak_idx] / (background + 1e-24))
    tremor_flag = (
        TREMOR_FLAG_BAND_HZ[0] <= peak_freq <= TREMOR_FLAG_BAND_HZ[1]
        and prominence >= TREMOR_MIN_PROMINENCE
        and entropy < TREMOR_MAX_ENTROPY
    )
    return round(peak_freq, 2), round(prominence, 2), round(entropy, 3), tremor_flag, effective_band


def _count_bursts(magnitude: np.ndarray, valid_mask: np.ndarray, fps: float) -> float:
    """Count distinct supra-threshold movement bursts per minute."""
    vals = magnitude[valid_mask]
    if vals.size < 10:
        return 0.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    thresh = max(med + BURST_MAD_SIGMA * mad, BURST_ABS_FLOOR)

    min_dist = max(1, int(round(BURST_REFRACTORY_SEC * fps)))
    count = sum(
        len(sp_signal.find_peaks(magnitude[lo:hi], height=thresh, distance=min_dist)[0])
        for lo, hi in _valid_runs(valid_mask)
    )
    valid_seconds = float(valid_mask.sum()) / fps
    if valid_seconds <= 0:
        return 0.0
    return float(count * (60.0 / valid_seconds))


def sanitize_and_analyze_region(
    region: str,
    trace: np.ndarray,
    fps: float,
    cut_indices: Sequence[int] = (),
) -> tuple[RegionResult, np.ndarray]:
    """Analyze one anatomical region trace; returns ``(RegionResult, energy_series)``."""
    note = REGION_NOTES.get(region)
    arr = np.asarray(trace, dtype=float)
    zero_energy = np.zeros(arr.size, dtype=float)

    if arr.size == 0 or np.isnan(arr).all():
        empty_reason = (
            "unsupported by standard 52-blendshape FaceLandmarker (no tongueOut channel); "
            "requires direct open-mouth exam"
            if region == "item_4_tongue_proxy"
            else "region not detected in active frames"
        )
        return (
            RegionResult(
                region=region,
                status="not_visible",
                reason=empty_reason,
                tracked_fraction=0.0,
                note=note,
            ),
            zero_energy,
        )

    filled, gap_fraction = _interpolate_gaps(arr)
    tracked_fraction = round(1.0 - gap_fraction, 3)

    if gap_fraction > MAX_GAP_FRACTION:
        return (
            RegionResult(
                region=region,
                status="not_visible",
                reason=(
                    f"tracked in only {tracked_fraction:.0%} of active frames "
                    f"(minimum {(1.0 - MAX_GAP_FRACTION):.0%})"
                ),
                tracked_fraction=tracked_fraction,
                note=note,
            ),
            zero_energy,
        )

    duration = arr.size / fps
    if duration < MIN_VALID_SECONDS:
        return (
            RegionResult(
                region=region,
                status="insufficient",
                reason=f"only {duration:.1f}s of active signal; need >= {MIN_VALID_SECONDS:.0f}s",
                tracked_fraction=tracked_fraction,
                note=note,
            ),
            zero_energy,
        )

    # Filter, differentiate, and run Welch PSD strictly inside each clean run
    # across both scene cuts and >0.5s contiguous NaN dropouts.
    runs = _clean_filtered_runs(arr, fps, cut_indices)
    if not runs:
        return (
            RegionResult(
                region=region,
                status="insufficient",
                reason="no continuous two-second interval after masking scene cuts and long dropouts",
                tracked_fraction=tracked_fraction,
                note=note,
            ),
            zero_energy,
        )

    valid_mask = np.zeros(arr.size, dtype=bool)
    amp = np.zeros(arr.size, dtype=float)
    vel = np.zeros(arr.size, dtype=float)
    for sl, part in runs:
        valid_mask[sl] = True
        amp[sl] = np.abs(part)
        vel[sl] = np.abs(np.gradient(part) * fps)

    # Combine amplitude excursion and velocity on clean frames.
    rms_vel = float(np.sqrt(np.mean(vel[valid_mask] ** 2)))
    p95_exc = float(np.percentile(amp[valid_mask], 95))
    burst_rate = _count_bursts(amp, valid_mask, fps)

    # Composite activity index: smooth, scale-consistent, strictly non-negative.
    activity = float(0.65 * rms_vel + 3.5 * p95_exc)

    peak_freq, prominence, entropy, tremor_flag, effective_band = _compute_spectral_metrics(
        [part for _, part in runs], fps
    )

    energy = np.where(valid_mask, 0.65 * vel + 3.5 * amp, 0.0)
    return (
        RegionResult(
            region=region,
            status="ok",
            tracked_fraction=tracked_fraction,
            rms_velocity=round(rms_vel, 4),
            p95_excursion=round(p95_exc, 4),
            burst_rate_per_min=round(burst_rate, 1),
            activity_index=round(activity, 4),
            peak_frequency_hz=peak_freq,
            peak_prominence_ratio=prominence,
            spectral_entropy=entropy,
            effective_tremor_band_hz=effective_band,
            rhythmic_tremor_flag=tremor_flag,
            note=note,
        ),
        energy,
    )


def select_peak_windows(
    region_energies: Mapping[str, np.ndarray],
    fps: float,
    cut_indices: Sequence[int] = (),
    window_s: float = 3.0,
    top_k: int = 2,
    start_offset_frames: int = 0,
) -> list[PeakWindow]:
    """Select top-k non-overlapping high-activity burst windows for Stage-2 VLM."""
    if not region_energies or fps <= 0:
        return []
    arrays = {k: np.asarray(v, dtype=float) for k, v in region_energies.items() if np.asarray(v).size > 0}
    if not arrays:
        return []
    n = min(v.size for v in arrays.values())
    win_len = max(1, int(round(window_s * fps)))
    if n < win_len:
        win_len = n

    cut_mask = build_cut_mask(n, cut_indices)
    z_sum = np.zeros(n, dtype=float)
    z_by_region: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        seg = v[:n]
        valid = seg[~cut_mask]
        if valid.size == 0 or np.std(valid) < 1e-9:
            continue
        z = np.clip((seg - np.median(valid)) / (np.std(valid) + 1e-9), 0.0, 10.0)
        z[cut_mask] = 0.0
        z_by_region[k] = z
        z_sum += z

    if not z_by_region:
        return []

    kernel = np.ones(win_len, dtype=float) / win_len
    scores = np.convolve(z_sum, kernel, mode="valid")
    if scores.size == 0:
        return []

    # Penalize windows that straddle a hard scene cut.
    if cut_indices:
        cut_penalty = np.convolve(cut_mask.astype(float), np.ones(win_len), mode="valid")
        scores = np.where(cut_penalty > 0, scores * 0.25, scores)

    chosen: list[PeakWindow] = []
    work = scores.copy()
    for _ in range(top_k):
        best_idx = int(np.argmax(work))
        best_score = float(work[best_idx])
        if best_score <= 0:
            break
        end_idx = best_idx + win_len
        reg_means = sorted(
            ((k, float(np.mean(z[best_idx:end_idx]))) for k, z in z_by_region.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        dom = [k for k, m in reg_means[:3] if m > 0.2]
        if not dom:
            dom = [reg_means[0][0]]
        chosen.append(
            PeakWindow(
                start_s=(start_offset_frames + best_idx) / fps,
                end_s=(start_offset_frames + end_idx) / fps,
                score=best_score,
                dominant_regions=dom,
            )
        )
        lo = max(0, best_idx - win_len + 1)
        hi = min(work.size, best_idx + win_len)
        work[lo:hi] = -1.0

    return chosen


def analyze_clip_traces(
    region_traces: Mapping[str, np.ndarray],
    fps: float,
    cut_indices: Sequence[int] = (),
    top_k_windows: int = 2,
    window_s: float = 3.0,
) -> ClipAnalysis:
    """Run QC, cut masking, per-region kinematics, and peak-window selection."""
    total_frames = max((np.asarray(v).size for v in region_traces.values()), default=0)

    if fps < MIN_FPS:
        return ClipAnalysis(
            ok=False,
            refusal_reason=f"frame rate {fps:.1f} fps below minimum {MIN_FPS:.0f} fps",
            fps=fps,
            total_frames=total_frames,
            active_start_frame=0,
            active_end_frame=0,
            active_duration_s=0.0,
            cut_indices=list(cut_indices),
            regions={},
        )

    start, end = trim_untracked_ends(region_traces)
    active_frames = max(0, end - start)
    active_duration = active_frames / fps if fps > 0 else 0.0

    if active_frames == 0:
        return ClipAnalysis(
            ok=False,
            refusal_reason="no valid landmark tracking data in any region",
            fps=fps,
            total_frames=total_frames,
            active_start_frame=0,
            active_end_frame=0,
            active_duration_s=0.0,
            cut_indices=list(cut_indices),
            regions={},
        )

    if active_duration < MIN_VALID_SECONDS:
        return ClipAnalysis(
            ok=False,
            refusal_reason=(
                f"only {active_duration:.1f}s of active patient footage; "
                f"need >= {MIN_VALID_SECONDS:.0f}s"
            ),
            fps=fps,
            total_frames=total_frames,
            active_start_frame=start,
            active_end_frame=end,
            active_duration_s=active_duration,
            cut_indices=list(cut_indices),
            regions={},
        )

    shifted_cuts = [int(c) - start for c in cut_indices if start < int(c) < end]
    regions: dict[str, RegionResult] = {}
    energies: dict[str, np.ndarray] = {}

    for reg in AIMS_REGIONS:
        raw = np.asarray(region_traces.get(reg, np.full(total_frames, np.nan)), dtype=float)
        sliced = raw[start:end] if raw.size >= end else np.full(active_frames, np.nan)
        res, eng = sanitize_and_analyze_region(reg, sliced, fps=fps, cut_indices=shifted_cuts)
        regions[reg] = res
        if res.status == "ok":
            energies[reg] = eng

    visible = [k for k, r in regions.items() if r.status == "ok"]
    if not visible:
        return ClipAnalysis(
            ok=False,
            refusal_reason="no AIMS region met visibility/duration gates",
            fps=fps,
            total_frames=total_frames,
            active_start_frame=start,
            active_end_frame=end,
            active_duration_s=active_duration,
            cut_indices=list(cut_indices),
            regions=regions,
        )

    peak_windows = select_peak_windows(
        energies,
        fps=fps,
        cut_indices=shifted_cuts,
        window_s=window_s,
        top_k=top_k_windows,
        start_offset_frames=start,
    )

    return ClipAnalysis(
        ok=True,
        refusal_reason=None,
        fps=fps,
        total_frames=total_frames,
        active_start_frame=start,
        active_end_frame=end,
        active_duration_s=active_duration,
        cut_indices=list(cut_indices),
        regions=regions,
        peak_windows=peak_windows,
    )


def compare_kinematic_profiles(
    baseline: ClipAnalysis,
    followup: ClipAnalysis,
    min_shared_regions: int = 3,
    active_floor: float = 0.01,
    baseline_face_roi_fraction: float | None = None,
    followup_face_roi_fraction: float | None = None,
) -> dict:
    """Compare baseline vs follow-up movement kinematics over shared visible regions.

    Uses equal-weighted averaging across active shared regions so large-scale
    limb metrics cannot drown out smaller-scale orofacial blendshape metrics.
    Refuses comparison when fewer than ``min_shared_regions`` overlap.
    """
    if not baseline.ok:
        return {"ok": False, "refusal_reason": f"baseline refused: {baseline.refusal_reason}"}
    if not followup.ok:
        return {"ok": False, "refusal_reason": f"followup refused: {followup.refusal_reason}"}

    if (
        not (np.isfinite(baseline.fps) and np.isfinite(followup.fps))
        or baseline.fps <= 0.0
        or followup.fps <= 0.0
        or abs(baseline.fps - followup.fps) / max(baseline.fps, followup.fps) > 0.02
    ):
        return {
            "ok": False,
            "refusal_reason": (
                f"frame rate mismatch ({baseline.fps:.2f} vs {followup.fps:.2f} fps); "
                "use clips with matching nominal frame rates"
            ),
        }

    floor = max(float(active_floor), 1e-6)
    shared = [
        r for r in AIMS_REGIONS
        if baseline.regions.get(r) and baseline.regions[r].status == "ok"
        and followup.regions.get(r) and followup.regions[r].status == "ok"
    ]
    if not shared:
        return {
            "ok": False,
            "refusal_reason": "zero mutually visible AIMS regions between baseline and followup",
        }
    if len(shared) < min_shared_regions:
        return {
            "ok": False,
            "refusal_reason": (
                f"insufficient anatomical overlap: only {len(shared)}/7 shared visible "
                f"regions (need >= {min_shared_regions})"
            ),
            "shared_regions": shared,
            "dropped_regions": [r for r in AIMS_REGIONS if r not in shared],
        }

    per_region: dict[str, dict] = {}
    base_sum = 0.0
    post_sum = 0.0
    active_log_ratios: list[float] = []
    for r in shared:
        b = baseline.regions[r]
        f = followup.regions[r]
        b_val = max(0.0, float(b.activity_index or 0.0))
        f_val = max(0.0, float(f.activity_index or 0.0))
        quiescent = max(b_val, f_val) < floor
        if quiescent:
            pct = 0.0
        else:
            denom = max(b_val, floor)
            pct = (f_val - b_val) / denom * 100.0
            active_log_ratios.append(float(np.log((f_val + floor) / (b_val + floor))))
        base_sum += b_val
        post_sum += f_val
        per_region[r] = {
            "baseline_activity": round(b_val, 4),
            "followup_activity": round(f_val, 4),
            "delta_pct": round(pct, 1),
            "quiescent": quiescent,
            "baseline_burst_per_min": b.burst_rate_per_min,
            "followup_burst_per_min": f.burst_rate_per_min,
            "tremor_flag_baseline": b.rhythmic_tremor_flag,
            "tremor_flag_followup": f.rhythmic_tremor_flag,
        }

    raw_sum_pct = ((post_sum - base_sum) / base_sum * 100.0) if base_sum > 0.0 else None
    composite_pct = (
        float((np.exp(np.mean(active_log_ratios)) - 1.0) * 100.0)
        if active_log_ratios
        else 0.0
    )
    result: dict = {
        "ok": True,
        "refusal_reason": None,
        "shared_regions": shared,
        "active_shared_regions": [r for r in shared if not per_region[r]["quiescent"]],
        "dropped_regions": [r for r in AIMS_REGIONS if r not in shared],
        "baseline_composite_activity": round(base_sum, 4),
        "followup_composite_activity": round(post_sum, 4),
        "composite_delta_pct": round(composite_pct, 1),
        "raw_sum_delta_pct": None if raw_sum_pct is None else round(raw_sum_pct, 1),
        "composite_method": "damped geometric mean over active shared regions",
        "per_region": per_region,
    }
    if baseline_face_roi_fraction is not None and followup_face_roi_fraction is not None:
        b_roi = round(float(baseline_face_roi_fraction), 3)
        f_roi = round(float(followup_face_roi_fraction), 3)
        result["baseline_face_roi_fraction"] = b_roi
        result["followup_face_roi_fraction"] = f_roi
        facial_regions = {
            "item_1_facial_expression",
            "item_2_lips_perioral",
            "item_3_jaw",
            "item_4_tongue_proxy",
        }
        if abs(f_roi - b_roi) > 0.30 and any(r in facial_regions for r in shared):
            result["tracking_mode_warning"] = (
                "face ROI fallback share differed by >30 percentage points between "
                "baseline and followup; facial delta may partly reflect detector-mode differences"
            )
        else:
            result["tracking_mode_warning"] = None
    return result
