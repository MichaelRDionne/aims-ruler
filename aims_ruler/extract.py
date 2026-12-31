"""Video -> multi-region MediaPipe traces, cut detection, and burst contact sheets.

All processing runs strictly locally on CPU/Metal via OpenCV + MediaPipe Tasks.
Model files (~15 MB total) are fetched once from Google's official MediaPipe
model bucket into ``~/.cache/aims-ruler/``.
"""

from __future__ import annotations

import math
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    _VIDEO_DEPS = True
except ImportError:  # pragma: no cover - exercised only without video extras
    _VIDEO_DEPS = False

_CACHE_DIR = Path.home() / ".cache" / "aims-ruler"

_MODEL_URLS = {
    "face": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    "pose": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
}

POSE_VISIBILITY_MIN = 0.55
CUT_ABS_DIFF_MIN = 28.0
CUT_MEDIAN_RATIO_MIN = 4.5

_FACE_BLENDSHAPES = {
    "facial": (
        "browDownLeft", "browDownRight", "browInnerUp",
        "browOuterUpLeft", "browOuterUpRight",
        "eyeBlinkLeft", "eyeBlinkRight", "cheekSquintLeft", "cheekSquintRight",
    ),
    "lips": (
        "mouthPucker", "mouthFunnel", "mouthStretchLeft", "mouthStretchRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugUpper", "mouthShrugLower",
        "mouthLeft", "mouthRight", "mouthPressLeft", "mouthPressRight",
    ),
    "jaw": ("jawOpen", "jawLeft", "jawRight", "jawForward"),
    "tongue": ("tongueOut",),
}


@dataclass
class ExtractedClip:
    fps: float
    total_frames: int
    width: int
    height: int
    cut_indices: list[int]
    region_traces: dict[str, np.ndarray]
    face_roi_fraction: float = 0.0


def _require_video_deps() -> None:
    if not _VIDEO_DEPS:
        raise RuntimeError(
            "mediapipe/opencv not installed. Install with: pip install -r "
            "requirements-video.txt (requires Python 3.11/3.12 for MediaPipe)."
        )


def _model_path(key: str) -> str:
    url = _MODEL_URLS[key]
    dest = _CACHE_DIR / Path(url).name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
        os.close(fd)
        try:
            urllib.request.urlretrieve(url, tmp_name)  # noqa: S310 - pinned official URL
            os.replace(tmp_name, dest)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return str(dest)


def _dist2d_px(a, b, width: float, height: float) -> float:
    """Euclidean distance in pixel coordinates (avoids aspect-ratio distortion)."""
    return math.hypot(
        (float(a.x) - float(b.x)) * width,
        (float(a.y) - float(b.y)) * height,
    )


def _seen_pt(p, threshold: float = POSE_VISIBILITY_MIN) -> bool:
    v = getattr(p, "visibility", None)
    return (
        0.0 <= float(p.x) <= 1.0
        and 0.0 <= float(p.y) <= 1.0
        and v is not None
        and threshold <= float(v) <= 1.0
    )


def _safe_fps(cap) -> float:
    raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(raw) or raw <= 0.0 or raw > 1000.0:
        cap.release()
        raise ValueError(f"missing or invalid video frame rate: {raw}")
    return raw


def _extract_face_metrics(face_blendshapes, face_landmarks, width: float, height: float) -> tuple[float, float, float, float]:
    """Compute (facial, lips, jaw, tongue) metrics with pixel-accurate IOD normalization.

    Note: MediaPipe's standard 52 blendshape labels do not include ``tongueOut``;
    ``item_4_tongue_proxy`` returns ``np.nan`` rather than fabricating a 0.0 trace.
    """
    bs = _blendshape_dict(face_blendshapes)
    lms = face_landmarks
    if len(lms) < 387:
        return (np.nan, np.nan, np.nan, np.nan)
    iod = _dist2d_px(lms[33], lms[263], width, height)
    if iod < 1.0:
        return (np.nan, np.nan, np.nan, np.nan)

    def _mean_bs(group: str) -> float:
        vals = [bs.get(k, np.nan) for k in _FACE_BLENDSHAPES[group]]
        if not all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in vals):
            return float("nan")
        return float(np.mean(vals))

    facial_val = _mean_bs("facial")
    lips_bs = _mean_bs("lips")
    mouth_open = _dist2d_px(lms[13], lms[14], width, height) / iod
    lips_val = float(0.65 * lips_bs + 0.35 * mouth_open) if math.isfinite(lips_bs) else float("nan")

    jaw_bs = _mean_bs("jaw")
    chin_rel = ((float(lms[152].x) - float(lms[168].x)) * width) / iod
    jaw_val = float(0.70 * jaw_bs + 0.30 * abs(chin_rel)) if math.isfinite(jaw_bs) else float("nan")

    # Standard 52-blendshape MediaPipe FaceLandmarker has no tongueOut channel.
    tongue_val = bs.get("tongueOut", np.nan)
    if not (isinstance(tongue_val, (int, float)) and 0.0 <= tongue_val <= 1.0):
        tongue_val = float("nan")
    return facial_val, lips_val, jaw_val, float(tongue_val)


def _pose_metrics(pl, width: float, height: float) -> tuple[float, float, float]:
    """Compute consistent joint-set (upper, lower, trunk) metrics normalized by shoulder width."""
    if pl is None or not (_seen_pt(pl[11]) and _seen_pt(pl[12])):
        return (np.nan, np.nan, np.nan)
    ls, rs = pl[11], pl[12]
    shoulder_w = _dist2d_px(ls, rs, width, height)
    if shoulder_w < 1.0:
        return (np.nan, np.nan, np.nan)
    mid = type(
        "P",
        (),
        {"x": 0.5 * (float(ls.x) + float(rs.x)), "y": 0.5 * (float(ls.y) + float(rs.y))},
    )()

    def _mean_dist(ids: tuple[int, ...]) -> float:
        if not all(_seen_pt(pl[i]) for i in ids):
            return float("nan")
        return float(np.mean([_dist2d_px(pl[i], mid, width, height) / shoulder_w for i in ids]))

    upper_val = _mean_dist((15, 16))
    lower_val = _mean_dist((25, 26, 27, 28))
    if _seen_pt(pl[0]):
        head_disp = _dist2d_px(pl[0], mid, width, height) / shoulder_w
        shoulder_tilt = ((float(ls.y) - float(rs.y)) * height) / shoulder_w
        trunk_val = float(0.65 * head_disp + 0.35 * abs(shoulder_tilt))
    else:
        trunk_val = float("nan")
    return upper_val, lower_val, trunk_val


def _pose_guided_head_crop(frame_bgr: np.ndarray, pose_landmarks, width: int, height: int) -> tuple[np.ndarray, int, int] | None:
    """Crop a square-padded, upscaled 256x256 head ROI guided by pose landmarks."""
    nose = pose_landmarks[0]
    if not _seen_pt(nose, 0.45):
        return None
    head_pts = [
        (float(pose_landmarks[i].x) * width, float(pose_landmarks[i].y) * height)
        for i in range(11)
        if _seen_pt(pose_landmarks[i], 0.35)
    ]
    if not head_pts:
        return None
    cx = float(np.mean([p[0] for p in head_pts]))
    cy = float(np.mean([p[1] for p in head_pts]))
    head_span = max(
        max((abs(p[0] - cx) for p in head_pts), default=0.0),
        max((abs(p[1] - cy) for p in head_pts), default=0.0),
    )
    ls, rs = pose_landmarks[11], pose_landmarks[12]
    shoulder_w_px = 0.0
    if _seen_pt(ls, 0.45) and _seen_pt(rs, 0.45):
        shoulder_w_px = _dist2d_px(ls, rs, float(width), float(height))

    half = max(int(round(0.85 * shoulder_w_px)), int(round(2.4 * head_span)), 36)
    x0 = max(0, int(round(cx)) - half)
    y0 = max(0, int(round(cy)) - half)
    x1 = min(width, int(round(cx)) + half)
    y1 = min(height, int(round(cy)) + half)
    if (x1 - x0) < 24 or (y1 - y0) < 24:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape[:2]
    side = max(crop_h, crop_w)
    if crop_h != side or crop_w != side:
        top = (side - crop_h) // 2
        bottom = side - crop_h - top
        left = (side - crop_w) // 2
        right = side - crop_w - left
        crop = cv2.copyMakeBorder(
            crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    upscaled = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
    return upscaled, side, side


def _detect_scene_cuts(frame_diffs: list[float], frame_luma: list[float] | None = None) -> list[int]:
    if len(frame_diffs) < 10:
        return []
    arr = np.asarray(frame_diffs, dtype=float)
    med = float(np.median(arr))
    thresh = max(CUT_ABS_DIFF_MIN, med * CUT_MEDIAN_RATIO_MIN)
    cuts = {i + 1 for i, d in enumerate(arr) if d > thresh}
    if frame_luma is not None:
        # Also flag dip-to-black transition frames so crossfades do not cause spikes.
        for i, lum in enumerate(frame_luma):
            if lum < 22.0:
                cuts.add(i)
    return sorted(cuts)


def _blendshape_dict(face_blendshapes) -> dict[str, float]:
    return {c.category_name: float(c.score) for c in face_blendshapes}


def _detect_roi_face_metrics(
    frame_bgr: np.ndarray,
    pose_landmarks,
    width: int,
    height: int,
    face_lm_img,
) -> tuple[float, float, float, float] | None:
    if not pose_landmarks:
        return None
    roi = _pose_guided_head_crop(frame_bgr, pose_landmarks[0], width, height)
    if roi is None:
        return None
    crop_bgr, crop_w, crop_h = roi
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
    fi_res = face_lm_img.detect(crop_img)
    if fi_res.face_blendshapes and fi_res.face_landmarks:
        return _extract_face_metrics(
            fi_res.face_blendshapes[0],
            fi_res.face_landmarks[0],
            float(crop_w),
            float(crop_h),
        )
    return None


def extract_clip_traces(video_path: str) -> ExtractedClip:
    """Run Face + Pose landmarkers across every frame of ``video_path``."""
    _require_video_deps()
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"cannot open video (not a regular file): {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"cannot open video: {video_path}")

    try:
        fps = _safe_fps(cap)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        face_opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path("face")),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        face_img_opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path("face")),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path("pose")),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        series: dict[str, list[float]] = {
            "item_1_facial_expression": [],
            "item_2_lips_perioral": [],
            "item_3_jaw": [],
            "item_4_tongue_proxy": [],
            "item_5_upper_extremities": [],
            "item_6_lower_extremities": [],
            "item_7_trunk_neck": [],
        }
        frame_diffs: list[float] = []
        frame_luma: list[float] = []
        prev_small = None
        frame_idx = 0
        prev_ts_ms = -1
        roi_hold_frames = max(1, int(round(1.0 * fps)))
        roi_mode = False
        full_frame_streak = 0
        face_roi_frames = 0

        with (
            vision.FaceLandmarker.create_from_options(face_opts) as face_lm,
            vision.FaceLandmarker.create_from_options(face_img_opts) as face_lm_img,
            vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm,
        ):
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                height, width = frame.shape[:2]

                gray_small = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 96)
                )
                frame_luma.append(float(np.mean(gray_small)))
                if prev_small is not None:
                    diff = float(np.mean(np.abs(gray_small.astype(np.float32) - prev_small)))
                    frame_diffs.append(diff)
                prev_small = gray_small.astype(np.float32)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(prev_ts_ms + 1, int(round(frame_idx * 1000.0 / fps)))
                prev_ts_ms = ts_ms

                # --- Pose (Items 5-7, with strict visibility & consistent joint sets) ---
                p_res = pose_lm.detect_for_video(image, ts_ms)
                pl = p_res.pose_landmarks[0] if p_res.pose_landmarks else None
                upper_val, lower_val, trunk_val = _pose_metrics(pl, float(width), float(height))

                # --- Face blendshapes + IOD-normalized geometry (Items 1-4) ---
                # Always run full-frame VIDEO detector so timestamps stay monotonic and
                # tracker state stays warm; hold pose-guided 256x256 ROI mode for 1.0s
                # after activation to avoid frame-by-frame mode flicker.
                f_res = face_lm.detect_for_video(image, ts_ms)
                has_full_face = bool(f_res.face_blendshapes and f_res.face_landmarks)
                face_metrics = None
                used_roi = False
                if roi_mode:
                    if has_full_face:
                        full_frame_streak += 1
                    else:
                        full_frame_streak = 0
                    if has_full_face and full_frame_streak >= roi_hold_frames:
                        roi_mode = False
                        full_frame_streak = 0
                        face_metrics = _extract_face_metrics(
                            f_res.face_blendshapes[0],
                            f_res.face_landmarks[0],
                            float(width),
                            float(height),
                        )
                    else:
                        face_metrics = _detect_roi_face_metrics(
                            frame, p_res.pose_landmarks, width, height, face_lm_img
                        )
                        if face_metrics is not None:
                            used_roi = True
                        else:
                            roi_mode = False
                            full_frame_streak = 0
                            if has_full_face:
                                face_metrics = _extract_face_metrics(
                                    f_res.face_blendshapes[0],
                                    f_res.face_landmarks[0],
                                    float(width),
                                    float(height),
                                )
                elif has_full_face:
                    face_metrics = _extract_face_metrics(
                        f_res.face_blendshapes[0],
                        f_res.face_landmarks[0],
                        float(width),
                        float(height),
                    )
                else:
                    face_metrics = _detect_roi_face_metrics(
                        frame, p_res.pose_landmarks, width, height, face_lm_img
                    )
                    if face_metrics is not None:
                        used_roi = True
                        roi_mode = True
                        full_frame_streak = 0

                if used_roi:
                    face_roi_frames += 1

                if face_metrics is not None:
                    facial_val, lips_val, jaw_val, tongue_val = face_metrics
                    series["item_1_facial_expression"].append(facial_val)
                    series["item_2_lips_perioral"].append(lips_val)
                    series["item_3_jaw"].append(jaw_val)
                    series["item_4_tongue_proxy"].append(tongue_val)
                else:
                    series["item_1_facial_expression"].append(np.nan)
                    series["item_2_lips_perioral"].append(np.nan)
                    series["item_3_jaw"].append(np.nan)
                    series["item_4_tongue_proxy"].append(np.nan)

                series["item_5_upper_extremities"].append(upper_val)
                series["item_6_lower_extremities"].append(lower_val)
                series["item_7_trunk_neck"].append(trunk_val)
                frame_idx += 1
    finally:
        cap.release()

    cuts = _detect_scene_cuts(frame_diffs, frame_luma)
    return ExtractedClip(
        fps=fps,
        total_frames=frame_idx,
        width=width,
        height=height,
        cut_indices=cuts,
        region_traces={k: np.asarray(v, dtype=float) for k, v in series.items()},
        face_roi_fraction=(face_roi_frames / frame_idx) if frame_idx > 0 else 0.0,
    )


def render_burst_contact_sheet(
    video_path: str,
    start_s: float,
    end_s: float,
    out_path: str,
    cols: int = 6,
    rows: int = 4,
    tile_max_dim: int = 260,
) -> str:
    """Render a timestamped ``cols x rows`` JPEG burst grid for a peak window."""
    _require_video_deps()
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"cannot open video (not a regular file): {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"cannot open video: {video_path}")
    header_h = 24
    try:
        fps = _safe_fps(cap)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n_tiles = cols * rows
        times = np.linspace(max(0.0, start_s), max(start_s, end_s), n_tiles)

        slots: list[np.ndarray | None] = [None] * n_tiles
        tile_w, tile_h = None, None
        for i, t in enumerate(times):
            raw_idx = max(0, int(round(t * fps)))
            idx = min(raw_idx, total - 1) if total > 0 else raw_idx
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            scale = tile_max_dim / float(max(w, h))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            if tile_w is None:
                tile_w, tile_h = nw, nh
            resized = cv2.resize(frame, (tile_w, tile_h))
            header = np.zeros((header_h, tile_w, 3), dtype=np.uint8)
            cv2.putText(
                header, f"t={t:.2f}s", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
            )
            slots[i] = np.vstack([header, resized])
    finally:
        cap.release()

    if tile_w is None or tile_h is None:
        raise RuntimeError(f"could not read frames from {video_path}")

    tiles = []
    for i, slot in enumerate(slots):
        if slot is not None:
            tiles.append(slot)
        else:
            blank = np.zeros((tile_h + header_h, tile_w, 3), dtype=np.uint8)
            cv2.putText(
                blank, f"t={times[i]:.2f}s [drop]", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 128, 255), 1, cv2.LINE_AA,
            )
            tiles.append(blank)

    row_imgs = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    grid = np.vstack(row_imgs)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
        raise OSError(f"could not write burst contact sheet: {dest}")
    return str(dest)
