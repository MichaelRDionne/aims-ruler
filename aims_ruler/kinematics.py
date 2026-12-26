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


def _fill_cut_segments_for_filter(
    trace: np.ndarray, cut_indices: Sequence[int], half_width: int = CUT_MASK_HALF_WIDTH
) -> np.ndarray:
    """Hold-shift baseline across hard cuts so bandpass filters do not ring."""
    arr = trace.copy()
    if arr.size == 0 or not cut_indices:
        return arr
    # Split into contiguous shot segments and remove each shot's median before filtering.
    cuts = sorted({int(c) for c in cut_indices if 0 < int(c) < arr.size})
    bounds = [0] + cuts + [arr.size]
    out = np.empty_like(arr)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        seg = arr[lo:hi]
        out[lo:hi] = seg - np.median(seg)
    return out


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
    filtered: np.ndarray, fps: float
) -> tuple[float, float, float, bool]:
    """Return (peak_freq_hz, prominence_ratio, spectral_entropy, rhythmic_tremor_flag)."""
    nyquist = fps / 2.0
    low, hi = TREMOR_CHECK_BAND_HZ[0], min(TREMOR_CHECK_BAND_HZ[1], nyquist * 0.9)
    if hi <= low or filtered.size < max(int(fps * 2), 32):
        return 0.0, 0.0, 1.0, False

    nperseg = min(filtered.size, max(int(fps * 2), 64))
    freqs, psd = sp_signal.welch(filtered, fs=fps, nperseg=nperseg)
    in_band = (freqs >= low) & (freqs <= hi)
    if int(in_band.sum()) < 4:
        return 0.0, 0.0, 1.0, False

    band_freqs = freqs[in_band]
    band_psd = psd[in_band]
    total_power = float(np.sum(band_psd))
    if total_power <= 1e-24:
        return 0.0, 0.0, 1.0, False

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
    return round(peak_freq, 2), round(prominence, 2), round(entropy, 3), tremor_flag


def _count_bursts(magnitude: np.ndarray, valid_mask: np.ndarray, fps: float) -> float:
    """Count distinct supra-threshold movement bursts per minute."""
    vals = magnitude[valid_mask]
    if vals.size < 10:
        return 0.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    thresh = max(med + BURST_MAD_SIGMA * mad, BURST_ABS_FLOOR)

    masked_mag = np.where(valid_mask, magnitude, 0.0)
    min_dist = max(1, int(round(BURST_REFRACTORY_SEC * fps)))
    peaks, _ = sp_signal.find_peaks(masked_mag, height=thresh, distance=min_dist)
    valid_seconds = float(valid_mask.sum()) / fps
    if valid_seconds <= 0:
        return 0.0
    return float(len(peaks) * (60.0 / valid_seconds))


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
        return (
            RegionResult(
                region=region,
                status="not_visible",
                reason="region not detected in active frames",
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

    # Zero-center each shot independently before filtering so hard cuts do not
    # induce step discontinuities or bandpass ringing.
    cut_free = _fill_cut_segments_for_filter(filled, cut_indices)
    filtered = _bandpass(cut_free, fps)

    cut_mask = build_cut_mask(arr.size, cut_indices)
    valid_mask = ~cut_mask
    if int(valid_mask.sum()) < max(10, int(fps * 2)):
        return (
            RegionResult(
                region=region,
                status="insufficient",
                reason="too few uncontaminated frames after masking scene cuts",
                tracked_fraction=tracked_fraction,
                note=note,
            ),
            zero_energy,
        )

    vel = np.abs(np.gradient(filtered) * fps)
    vel[cut_mask] = 0.0
    amp = np.abs(filtered)
    amp[cut_mask] = 0.0

    # Combine amplitude excursion and velocity on clean frames.
    rms_vel = float(np.sqrt(np.mean(vel[valid_mask] ** 2)))
    p95_exc = float(np.percentile(amp[valid_mask], 95))
    burst_rate = _count_bursts(amp, valid_mask, fps)

    # Composite activity index: smooth, scale-consistent, strictly non-negative.
    activity = float(0.65 * rms_vel + 3.5 * p95_exc)

    peak_freq, prominence, entropy, tremor_flag = _compute_spectral_metrics(
        filtered, fps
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
        lo = max(0, best_idx - win_len)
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
    baseline: ClipAnalysis, followup: ClipAnalysis
) -> dict:
    """Compare baseline vs follow-up movement kinematics over shared visible regions."""
    if not baseline.ok:
        return {"ok": False, "refusal_reason": f"baseline refused: {baseline.refusal_reason}"}
    if not followup.ok:
        return {"ok": False, "refusal_reason": f"followup refused: {followup.refusal_reason}"}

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

    per_region: dict[str, dict] = {}
    base_sum = 0.0
    post_sum = 0.0
    for r in shared:
        b = baseline.regions[r]
        f = followup.regions[r]
        b_val = float(b.activity_index or 0.0)
        f_val = float(f.activity_index or 0.0)
        pct = ((f_val - b_val) / b_val * 100.0) if b_val > 1e-6 else 0.0
        base_sum += b_val
        post_sum += f_val
        per_region[r] = {
            "baseline_activity": round(b_val, 4),
            "followup_activity": round(f_val, 4),
            "delta_pct": round(pct, 1),
            "baseline_burst_per_min": b.burst_rate_per_min,
            "followup_burst_per_min": f.burst_rate_per_min,
            "tremor_flag_baseline": b.rhythmic_tremor_flag,
            "tremor_flag_followup": f.rhythmic_tremor_flag,
        }

    composite_pct = ((post_sum - base_sum) / base_sum * 100.0) if base_sum > 1e-6 else 0.0
    return {
        "ok": True,
        "refusal_reason": None,
        "shared_regions": shared,
        "dropped_regions": [r for r in AIMS_REGIONS if r not in shared],
        "baseline_composite_activity": round(base_sum, 4),
        "followup_composite_activity": round(post_sum, 4),
        "composite_delta_pct": round(composite_pct, 1),
        "per_region": per_region,
    }
