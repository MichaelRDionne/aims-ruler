#!/usr/bin/env python3
"""Compare baseline vs. follow-up movement-exam clips over shared visible regions.

Usage:
    python compare_pair.py --baseline pre.mp4 --followup post.mp4
    python compare_pair.py --baseline pre.mp4 --followup post.mp4 --vlm gemini --attest-public-non-phi --json
    python compare_pair.py --baseline pre.mp4 --followup post.mp4 --vlm openai --attest-public-non-phi --json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from aims_ruler.kinematics import analyze_clip_traces, compare_kinematic_profiles
from aims_ruler.vlm import (
    assert_cloud_egress_safe,
    assert_public_dir_and_attestation,
    run_vlm_observer,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="baseline video clip path")
    ap.add_argument("--followup", required=True, help="follow-up video clip path")
    ap.add_argument(
        "--vlm",
        choices=("none", "gemini", "openai", "local-qwen3-vl", "local-qwen4-moe"),
        default="none",
        help="optional Stage-2 VLM observer run on baseline and follow-up burst sheets",
    )
    ap.add_argument(
        "--attest-public-non-phi",
        action="store_true",
        help="attest that input clips are public, non-PHI research media (required for cloud VLMs)",
    )
    ap.add_argument(
        "--min-shared-regions",
        type=int,
        choices=range(1, 8),
        default=3,
        help="minimum mutually visible AIMS regions required for composite delta (default: 3)",
    )
    ap.add_argument("--json", action="store_true", help="emit JSON output")
    args = ap.parse_args()

    if args.vlm in ("gemini", "openai"):
        try:
            assert_cloud_egress_safe(args.baseline, args.followup)
            assert_public_dir_and_attestation(
                args.baseline,
                args.followup,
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

    b_ext = extract_clip_traces(args.baseline)
    f_ext = extract_clip_traces(args.followup)
    b_res = analyze_clip_traces(b_ext.region_traces, fps=b_ext.fps, cut_indices=b_ext.cut_indices)
    f_res = analyze_clip_traces(f_ext.region_traces, fps=f_ext.fps, cut_indices=f_ext.cut_indices)
    comp = compare_kinematic_profiles(
        b_res,
        f_res,
        min_shared_regions=args.min_shared_regions,
        baseline_face_roi_fraction=b_ext.face_roi_fraction,
        followup_face_roi_fraction=f_ext.face_roi_fraction,
    )

    payload = {
        "comparison": comp,
        "baseline_face_roi_fraction": round(b_ext.face_roi_fraction, 3),
        "followup_face_roi_fraction": round(f_ext.face_roi_fraction, 3),
        "baseline": b_res.to_dict(),
        "followup": f_res.to_dict(),
    }

    if comp.get("ok") and args.vlm != "none":
        with tempfile.TemporaryDirectory(prefix="aims_pair_") as tmpdir:
            if b_res.peak_windows:
                b_sheets = [
                    render_burst_contact_sheet(
                        args.baseline, w.start_s, w.end_s, str(Path(tmpdir) / f"b_{i}.jpg")
                    )
                    for i, w in enumerate(b_res.peak_windows[:1])
                ]
                payload["baseline_vlm"] = run_vlm_observer(
                    args.vlm,
                    b_res,
                    b_sheets,
                    source_paths=(args.baseline,),
                    attested_public_non_phi=args.attest_public_non_phi,
                )
            else:
                payload["baseline_vlm"] = {
                    "ok": False,
                    "backend": args.vlm,
                    "skipped": True,
                    "reason": "no supra-baseline burst windows detected",
                }
            if f_res.peak_windows:
                f_sheets = [
                    render_burst_contact_sheet(
                        args.followup, w.start_s, w.end_s, str(Path(tmpdir) / f"f_{i}.jpg")
                    )
                    for i, w in enumerate(f_res.peak_windows[:1])
                ]
                payload["followup_vlm"] = run_vlm_observer(
                    args.vlm,
                    f_res,
                    f_sheets,
                    source_paths=(args.followup,),
                    attested_public_non_phi=args.attest_public_non_phi,
                )
            else:
                payload["followup_vlm"] = {
                    "ok": False,
                    "backend": args.vlm,
                    "skipped": True,
                    "reason": "no supra-baseline burst windows detected",
                }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0 if comp.get("ok") else 1

    if not comp.get("ok"):
        print(f"REFUSED: {comp.get('refusal_reason')}")
        return 1

    print(
        f"composite movement delta: {comp['composite_delta_pct']:+.1f}% "
        f"(shared regions: {len(comp['shared_regions'])}/7)"
    )
    if comp.get("tracking_mode_warning"):
        print(f"warning: {comp['tracking_mode_warning']}")
    for r, row in comp["per_region"].items():
        print(
            f"  {r:26s} {row['baseline_activity']:.3f} -> {row['followup_activity']:.3f} "
            f"({row['delta_pct']:+.1f}%)"
        )
    for key in ("baseline_vlm", "followup_vlm"):
        if key in payload:
            print(f"\n{key}:")
            print(json.dumps(payload[key], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
