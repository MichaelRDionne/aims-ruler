"""Video -> multi-region MediaPipe traces, cut detection, and burst contact sheets.

All processing runs strictly locally on CPU/Metal via OpenCV + MediaPipe Tasks.
Model files (~15 MB total) are fetched once from Google's official MediaPipe
model bucket into ``~/.cache/aims-ruler/``.
"""

from __future__ import annotations

import math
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
    "hand": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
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
        urllib.request.urlretrieve(url, dest)  # noqa: S310 - pinned official URL
    return str(dest)


def _dist2d(a, b) -> float:
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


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


def extract_clip_traces(video_path: str) -> ExtractedClip:
    """Run Face + Hand + Pose landmarkers across every frame of ``video_path``."""
    _require_video_deps()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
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

    with (
        vision.FaceLandmarker.create_from_options(face_opts) as face_lm,
        vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm,
    ):
        while True:
            ok, frame = cap.read()
            if not ok:
                break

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
            ts_ms = int(round(frame_idx * 1000.0 / fps))

            # --- Face blendshapes + IOD-normalized geometry (Items 1-4) ---
            f_res = face_lm.detect_for_video(image, ts_ms)
            if f_res.face_blendshapes and f_res.face_landmarks:
                bs = _blendshape_dict(f_res.face_blendshapes[0])
                lms = f_res.face_landmarks[0]
                iod = max(_dist2d(lms[33], lms[263]), 1e-4)  # outer-ish eye corners

                facial_val = float(
                    np.mean([bs.get(k, 0.0) for k in _FACE_BLENDSHAPES["facial"]])
                )
                lips_bs = float(
                    np.mean([bs.get(k, 0.0) for k in _FACE_BLENDSHAPES["lips"]])
                )
                mouth_open = _dist2d(lms[13], lms[14]) / iod
                lips_val = 0.65 * lips_bs + 0.35 * mouth_open

                jaw_bs = float(
                    np.mean([bs.get(k, 0.0) for k in _FACE_BLENDSHAPES["jaw"]])
                )
                chin_rel = (float(lms[152].x) - float(lms[168].x)) / iod
                jaw_val = 0.70 * jaw_bs + 0.30 * abs(chin_rel)

                tongue_val = bs.get("tongueOut", 0.0)

                series["item_1_facial_expression"].append(facial_val)
                series["item_2_lips_perioral"].append(lips_val)
                series["item_3_jaw"].append(jaw_val)
                series["item_4_tongue_proxy"].append(tongue_val)
            else:
                series["item_1_facial_expression"].append(np.nan)
                series["item_2_lips_perioral"].append(np.nan)
                series["item_3_jaw"].append(np.nan)
                series["item_4_tongue_proxy"].append(np.nan)

            # --- Pose (Items 5-7, with strict visibility gating) ---
            p_res = pose_lm.detect_for_video(image, ts_ms)
            upper_val = np.nan
            lower_val = np.nan
            trunk_val = np.nan
            shoulder_w = None

            if p_res.pose_landmarks:
                pl = p_res.pose_landmarks[0]
                ls, rs = pl[11], pl[12]
                if ls.visibility >= POSE_VISIBILITY_MIN and rs.visibility >= POSE_VISIBILITY_MIN:
                    shoulder_w = max(_dist2d(ls, rs), 1e-4)
                    mid_x = 0.5 * (float(ls.x) + float(rs.x))
                    mid_y = 0.5 * (float(ls.y) + float(rs.y))
                    # Head nod/tilt + shoulder height/sway normalized by shoulder width
                    nose = pl[0]
                    head_disp = _dist2d(nose, type("P", (), {"x": mid_x, "y": mid_y})()) / shoulder_w
                    shoulder_tilt = (float(ls.y) - float(rs.y)) / shoulder_w
                    trunk_val = 0.65 * head_disp + 0.35 * abs(shoulder_tilt)

                    # Wrists relative to shoulder midpoint
                    w_dists = []
                    for idx in (15, 16):  # left/right wrist
                        if pl[idx].visibility >= POSE_VISIBILITY_MIN:
                            w_dists.append(
                                _dist2d(pl[idx], type("P", (), {"x": mid_x, "y": mid_y})()) / shoulder_w
                            )
                    if w_dists:
                        upper_val = float(np.mean(w_dists))

                    # Knees/ankles relative to shoulder midpoint (strict visibility)
                    l_dists = []
                    for idx in (25, 26, 27, 28):
                        if pl[idx].visibility >= POSE_VISIBILITY_MIN:
                            l_dists.append(
                                _dist2d(pl[idx], type("P", (), {"x": mid_x, "y": mid_y})()) / shoulder_w
                            )
                    if len(l_dists) >= 2:
                        lower_val = float(np.mean(l_dists))

            series["item_5_upper_extremities"].append(upper_val)
            series["item_6_lower_extremities"].append(lower_val)
            series["item_7_trunk_neck"].append(trunk_val)
            frame_idx += 1

    cap.release()
    cuts = _detect_scene_cuts(frame_diffs, frame_luma)
    return ExtractedClip(
        fps=fps,
        total_frames=frame_idx,
        width=width,
        height=height,
        cut_indices=cuts,
        region_traces={k: np.asarray(v, dtype=float) for k, v in series.items()},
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
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_tiles = cols * rows
    times = np.linspace(max(0.0, start_s), max(start_s, end_s), n_tiles)

    tiles = []
    tile_w, tile_h = None, None
    for t in times:
        idx = min(max(0, int(round(t * fps))), max(0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            if tile_w and tile_h:
                tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
            continue
        h, w = frame.shape[:2]
        scale = tile_max_dim / float(max(w, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        if tile_w is None:
            tile_w, tile_h = nw, nh
        resized = cv2.resize(frame, (tile_w, tile_h))
        label = f"t={t:.2f}s"
        cv2.rectangle(resized, (2, 2), (112, 24), (0, 0, 0), -1)
        cv2.putText(
            resized, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(resized)
    cap.release()

    if not tiles or tile_w is None or tile_h is None:
        raise RuntimeError(f"could not read frames from {video_path}")

    while len(tiles) < n_tiles:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    row_imgs = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    grid = np.vstack(row_imgs)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return str(dest)
