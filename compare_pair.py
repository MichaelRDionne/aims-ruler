#!/usr/bin/env python3
"""Compare baseline vs. follow-up movement-exam clips over shared visible regions.

Usage:
    python compare_pair.py --baseline pre.mp4 --followup post.mp4
    python compare_pair.py --baseline pre.mp4 --followup post.mp4 --vlm gemini --json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from aims_ruler.kinematics import analyze_clip_traces, compare_kinematic_profiles
from aims_ruler.vlm import run_vlm_observer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="baseline video clip path")
    ap.add_argument("--followup", required=True, help="follow-up video clip path")
    ap.add_argument(
        "--vlm",
        choices=("none", "gemini", "local-qwen3-vl", "local-qwen4-moe"),
        default="none",
        help="optional Stage-2 VLM observer run on baseline and follow-up burst sheets",
    )
    ap.add_argument("--json", action="store_true", help="emit JSON output")
    args = ap.parse_args()

    try:
        from aims_ruler.extract import extract_clip_traces, render_burst_contact_sheet
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    b_ext = extract_clip_traces(args.baseline)
    f_ext = extract_clip_traces(args.followup)
    b_res = analyze_clip_traces(b_ext.region_traces, fps=b_ext.fps, cut_indices=b_ext.cut_indices)
    f_res = analyze_clip_traces(f_ext.region_traces, fps=f_ext.fps, cut_indices=f_ext.cut_indices)
    comp = compare_kinematic_profiles(b_res, f_res)

    payload = {
        "comparison": comp,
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
                payload["baseline_vlm"] = run_vlm_observer(args.vlm, b_res, b_sheets)
            if f_res.peak_windows:
                f_sheets = [
                    render_burst_contact_sheet(
                        args.followup, w.start_s, w.end_s, str(Path(tmpdir) / f"f_{i}.jpg")
                    )
                    for i, w in enumerate(f_res.peak_windows[:1])
                ]
                payload["followup_vlm"] = run_vlm_observer(args.vlm, f_res, f_sheets)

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
    for r, row in comp["per_region"].items():
        print(
            f"  {r:26s} {row['baseline_activity']:.3f} -> {row['followup_activity']:.3f} "
            f"({row['delta_pct']:+.1f}%)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
