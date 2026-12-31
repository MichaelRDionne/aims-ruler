#!/usr/bin/env python3
"""Analyze a movement-exam video clip across AIMS Items 1-7.

Stage 1 runs full-FPS MediaPipe kinematics (Face blendshapes + Pose)
with hard-cut masking, rhythmic-tremor separation, and off-camera visibility
gates. Stage 2 optionally feeds high-FPS peak-burst contact sheets to a cloud
or local VLM observer.

Usage:
    python analyze_aims.py clip.mp4
    python analyze_aims.py clip.mp4 --vlm gemini --attest-public-non-phi --json
    python analyze_aims.py clip.mp4 --vlm openai --attest-public-non-phi --json
    python analyze_aims.py clip.mp4 --vlm local-qwen3-vl
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from aims_ruler.kinematics import analyze_clip_traces
from aims_ruler.vlm import (
    assert_cloud_egress_safe,
    assert_public_dir_and_attestation,
    run_vlm_observer,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", help="path to video clip (mp4/mov/webm)")
    ap.add_argument(
        "--vlm",
        choices=("none", "gemini", "openai", "local-qwen3-vl", "local-qwen4-moe"),
        default="none",
        help="optional Stage-2 VLM burst observer",
    )
    ap.add_argument(
        "--attest-public-non-phi",
        action="store_true",
        help="attest that input clip is public, non-PHI research media (required for cloud VLMs)",
    )
    ap.add_argument("--json", action="store_true", help="emit JSON instead of prose")
    args = ap.parse_args()

    if args.vlm in ("gemini", "openai"):
        try:
            assert_cloud_egress_safe(args.video)
            assert_public_dir_and_attestation(
                args.video,
                attested_public_non_phi=args.attest_public_non_phi,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        from aims_ruler.extract import extract_clip_traces, render_burst_contact_sheet
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    ext = extract_clip_traces(args.video)
    analysis = analyze_clip_traces(
        ext.region_traces,
        fps=ext.fps,
        cut_indices=ext.cut_indices,
    )
    payload = analysis.to_dict()
    payload["face_roi_fraction"] = round(ext.face_roi_fraction, 3)

    if analysis.ok and args.vlm != "none":
        if analysis.peak_windows:
            with tempfile.TemporaryDirectory(prefix="aims_burst_") as tmpdir:
                sheets = []
                for idx, win in enumerate(analysis.peak_windows):
                    sheet_path = str(Path(tmpdir) / f"burst_{idx}.jpg")
                    sheets.append(
                        render_burst_contact_sheet(
                            args.video, win.start_s, win.end_s, sheet_path
                        )
                    )
                payload["vlm_observer"] = run_vlm_observer(
                    args.vlm,
                    analysis,
                    sheets,
                    source_paths=(args.video,),
                    attested_public_non_phi=args.attest_public_non_phi,
                )
        else:
            payload["vlm_observer"] = {
                "ok": False,
                "backend": args.vlm,
                "skipped": True,
                "reason": "no supra-baseline burst windows detected",
            }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0 if analysis.ok else 1

    if not analysis.ok:
        print(f"INSUFFICIENT FOR QUANTIFICATION: {analysis.refusal_reason}")
        return 1

    print(
        f"active duration: {analysis.active_duration_s:.1f}s @ {analysis.fps:.1f} fps "
        f"(scene cuts masked: {len(analysis.cut_indices)}, face ROI: {ext.face_roi_fraction:.0%})"
    )
    for reg, r in analysis.regions.items():
        if r.status == "ok":
            tremor_note = " [RHYTHMIC TREMOR FLAG]" if r.rhythmic_tremor_flag else ""
            print(
                f"  {reg:26s} activity={r.activity_index:.3f} "
                f"bursts/min={r.burst_rate_per_min:.1f} "
                f"peak={r.peak_frequency_hz:.2f}Hz (ent={r.spectral_entropy:.2f})"
                f"{tremor_note}"
            )
        else:
            print(f"  {reg:26s} {r.status}: {r.reason}")

    if "vlm_observer" in payload:
        print("\nStage-2 VLM observer:")
        print(json.dumps(payload["vlm_observer"], indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
