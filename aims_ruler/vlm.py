"""Stage-2 VLM observer for high-FPS peak-burst contact sheets.

Supports four backends:
  - ``gemini``: Cloud VLM (default ``gemini-2.5-pro``, override via
    ``AIMS_RULER_GEMINI_MODEL``) via ``GEMINI_API_KEY`` or macOS Keychain item
    ``gemini-api``. Public/non-PHI clips only (requires
    ``AIMS_RULER_PUBLIC_DIRS`` + ``--attest-public-non-phi``).
  - ``openai``: Cloud VLM (default ``gpt-4.1``, override via
    ``AIMS_RULER_OPENAI_MODEL``) via ``OPENAI_API_KEY``. Public/non-PHI clips
    only (requires ``AIMS_RULER_PUBLIC_DIRS`` + ``--attest-public-non-phi``).
  - ``local-qwen3-vl``: 100% offline ``unsloth/Qwen3-VL-8B-Instruct-GGUF``
    (UD-Q4_K_XL + mmproj-BF16, ~6.3 GB) via Homebrew ``llama-mtmd-cli``.
  - ``local-qwen4-moe``: Optional, unbenchmarked offline preset for
    ``unsloth/Qwen4-35B-A3B-GGUF`` (UD-Q4_K_M + mmproj-BF16, ~36 GB, 3B active
    MoE) via ``llama-mtmd-cli``.

Every response passes through ``validate_vlm_output()``, which strips markdown
fences, enforces JSON schema keys, attaches a non-diagnostic disclaimer, and
locks any Stage-1 ``not_visible`` region so the VLM cannot hallucinate findings
for off-camera anatomy.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path
from typing import Sequence

from aims_ruler.kinematics import AIMS_REGIONS, ClipAnalysis

MODEL_CACHE_DIR = Path.home() / ".cache" / "aims-ruler" / "models"
GEMINI_MODEL = os.environ.get("AIMS_RULER_GEMINI_MODEL", "gemini-2.5-pro")
OPENAI_MODEL = os.environ.get("AIMS_RULER_OPENAI_MODEL", "gpt-4.1")

LOCAL_PRESETS = {
    "local-qwen3-vl": {
        "repo": "unsloth/Qwen3-VL-8B-Instruct-GGUF",
        "model_files": ["Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"],
        "mmproj_file": "mmproj-BF16.gguf",
    },
    "local-qwen4-moe": {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "model_files": [
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        ],
        "mmproj_file": "mmproj-BF16.gguf",
    },
}

REQUIRED_KEYS = (
    "exam_context",
    "region_observations",
    "voluntary_movement_confounds",
    "movement_confounds_and_mimics",
)

# Fail-closed clinical-media airlock.
#
# Only the local boot/Data/home devices and volumes explicitly allowlisted via
# AIMS_RULER_PUBLIC_VOLUMES (os.pathsep-separated /Volumes names or absolute mount paths)
# are permitted for cloud egress. Any other mounted device, unallowlisted /Volumes/* path,
# disk-image container, or FFmpeg/OpenCV protocol URI is refused fail-closed.
_VOLUMES_ROOT = "/Volumes"
_PROTECTED_ARCHIVE_SUFFIXES = (
    ".sparsebundle", ".sparseimage", ".dmg", ".hc", ".tc", ".img", ".iso"
)
_BLOCKED_PLAYLIST_SUFFIXES = (".ffconcat", ".m3u", ".m3u8", ".pls", ".asx")
_URLISH_PREFIX_RE = re.compile(
    r"^(?:subfile,|(?:file|concat|cache|async|crypto|data|fd|pipe|https?|rtsp|rtmp|smb|sftp|ftp|udp|tcp|tls|mms|mmsh|mmst|gopher|rist|srt):)",
    re.IGNORECASE,
)


def _stat_dev(path: str | os.PathLike[str]) -> int | None:
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def _allowed_volume_names() -> set[str]:
    raw = os.environ.get("AIMS_RULER_PUBLIC_VOLUMES", "")
    names: set[str] = set()
    for item in raw.split(os.pathsep):
        cleaned = item.strip()
        if not cleaned:
            continue
        if cleaned.startswith("/"):
            vol_name = _volume_name_under_root(Path(cleaned))
            if vol_name is None:
                continue
            cleaned = vol_name
        names.add(unicodedata.normalize("NFKC", cleaned).casefold())
    return names


def _volume_name_under_root(path_obj: Path) -> str | None:
    if not path_obj.is_absolute():
        return None
    norm_parts = [unicodedata.normalize("NFKC", part).casefold() for part in path_obj.parts]
    root_name = _VOLUMES_ROOT.strip("/").casefold()
    if len(norm_parts) >= 3 and norm_parts[1] == root_name:
        return path_obj.parts[2]
    # macOS APFS Data-volume firmlink alias: /System/Volumes/Data/Volumes/<vol>
    if len(norm_parts) >= 6 and norm_parts[1:5] == ["system", "volumes", "data", root_name]:
        return path_obj.parts[5]
    return None


def _is_boot_root_symlink(vol_name: str) -> bool:
    vol_entry = Path(_VOLUMES_ROOT) / vol_name
    try:
        return vol_entry.is_symlink() and vol_entry.resolve(strict=False) == Path("/")
    except (OSError, RuntimeError):
        return False
_TEMPLATE_MARKERS = (
    "<choose one:",
    "<specific visual finding",
    "<external protrusion",
    "<concrete speech",
    "<phenomenology-based",
    "<1-2 sentences",
)


def _allowed_public_dirs() -> list[Path]:
    raw = os.environ.get("AIMS_RULER_PUBLIC_DIRS", "")
    dirs: list[Path] = []
    for item in raw.split(os.pathsep):
        cleaned = item.strip()
        if not cleaned:
            continue
        p = Path(cleaned).expanduser()
        if not p.is_absolute():
            continue
        try:
            dirs.append(p.resolve(strict=False))
        except (OSError, RuntimeError):
            continue
    return dirs


def assert_public_dir_and_attestation(
    *source_paths: str | os.PathLike[str],
    attested_public_non_phi: bool = False,
) -> None:
    """Layer-1 opt-in gate for cloud VLM egress.

    Storage-location checks cannot inspect video pixels for PHI, so cloud
    backends require BOTH explicit user attestation (``--attest-public-non-phi``)
    AND every source clip residing inside an explicitly allowlisted directory
    in ``AIMS_RULER_PUBLIC_DIRS``.
    """
    if not attested_public_non_phi:
        raise RuntimeError(
            "Cloud egress blocked: pass --attest-public-non-phi to attest that these "
            "source clips are public, non-PHI research media. (Path guards cannot inspect "
            "video pixels for PHI.)"
        )
    allowed_dirs = _allowed_public_dirs()
    if not allowed_dirs:
        raise RuntimeError(
            "Cloud egress blocked: AIMS_RULER_PUBLIC_DIRS is empty. Set it to "
            "os.pathsep-separated absolute directories containing only public, "
            "non-PHI media before using a cloud VLM backend."
        )
    if not source_paths:
        raise RuntimeError("Cloud egress blocked: source_paths required for allowlist check.")
    for raw in source_paths:
        p = Path(os.fspath(raw)).expanduser()
        abs_p = p if p.is_absolute() else (Path.cwd() / p)
        try:
            resolved_p = abs_p.resolve(strict=False)
        except (OSError, RuntimeError):
            raise RuntimeError(
                f"Cloud egress blocked '{raw}': path could not be safely resolved."
            ) from None
        if not any(resolved_p == d or resolved_p.is_relative_to(d) for d in allowed_dirs):
            raise RuntimeError(
                f"Cloud egress blocked '{raw}': path is outside AIMS_RULER_PUBLIC_DIRS. "
                "Even boot-volume folders such as ~/Downloads are refused unless explicitly "
                "allowlisted and attested."
            )


def _get_gemini_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if sys.platform == "darwin":
        res = subprocess.run(
            ["security", "find-generic-password", "-s", "gemini-api", "-w"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    raise RuntimeError(
        "GEMINI_API_KEY not found in environment or macOS Keychain ('gemini-api')."
    )


def build_observer_prompt(analysis: ClipAnalysis) -> str:
    """Construct strict JSON prompt pairing Stage-1 kinematics with burst frames."""
    summary = {
        "active_duration_s": round(analysis.active_duration_s, 2),
        "n_scene_cuts": len(analysis.cut_indices),
        "visible_regions": [k for k, r in analysis.regions.items() if r.status == "ok"],
        "not_visible_regions": [k for k, r in analysis.regions.items() if r.status == "not_visible"],
        "rhythmic_tremor_flags": [k for k, r in analysis.regions.items() if r.rhythmic_tremor_flag],
        "regions": {
            k: {
                "status": r.status,
                "activity_index": r.activity_index,
                "burst_rate_per_min": r.burst_rate_per_min,
                "peak_frequency_hz": r.peak_frequency_hz,
                "rhythmic_tremor_flag": r.rhythmic_tremor_flag,
            }
            for k, r in analysis.regions.items()
        },
        "burst_windows": [w.to_dict() for w in analysis.peak_windows],
    }
    return (
        "Nonclinical movement-research video review of timestamped 6x4 burst contact sheets. "
        "DO NOT diagnose tardive dyskinesia or provide medical advice. Describe ONLY "
        "observable movement phenomenology and voluntary/exam confounds.\n\n"
        f"Stage-1 deterministic kinematics JSON:\n{json.dumps(summary, indent=2)}\n\n"
        "Respond with STRICT JSON ONLY (no prose outside JSON). Replace every angle-bracket "
        "instruction with concrete visual findings from the attached image grid (do NOT echo "
        "the instructions themselves):\n"
        "{\n"
        '  "exam_context": "<choose one: rest | talking | activation_maneuver | mixed | unclear>",\n'
        '  "region_observations": {\n'
        '    "item_1_facial_expression": "<specific visual finding with timestamps, or not_visible>",\n'
        '    "item_2_lips_perioral": "<specific visual finding with timestamps, or not_visible>",\n'
        '    "item_3_jaw": "<specific visual finding with timestamps, or not_visible>",\n'
        '    "item_4_tongue_proxy": "<external protrusion/cheek finding; note intraoral resting view needed>",\n'
        '    "item_5_upper_extremities": "<specific visual finding with timestamps, or not_visible>",\n'
        '    "item_6_lower_extremities": "<specific visual finding with timestamps, or not_visible>",\n'
        '    "item_7_trunk_neck": "<specific visual finding with timestamps, or not_visible>"\n'
        "  },\n"
        '  "voluntary_movement_confounds": ["<concrete speech, posture shift, or transition observed>"],\n'
        '  "movement_confounds_and_mimics": ["<observable movement mimics or confounds only>"],\n'
        '  "summary": "<1-2 sentences describing what visibly moved across the timestamps>"\n'
        "}\n"
        "For any region listed in not_visible_regions, you MUST write \"not_visible\"."
    )


def _trusted_egress_devs() -> set[int]:
    """Devices cloud egress may read from; every other mount device is refused."""
    roots = ("/", "/System/Volumes/Data", "/tmp", "/var/tmp", os.path.expanduser("~"))
    devs = {d for d in map(_stat_dev, roots) if d is not None}
    allowed = _allowed_volume_names()
    mounts: list[Path] = []
    try:
        for entry in Path(_VOLUMES_ROOT).iterdir():
            norm_name = unicodedata.normalize("NFKC", entry.name).casefold()
            if norm_name in allowed:
                mounts.append(entry)
    except OSError:
        pass
    for item in os.environ.get("AIMS_RULER_PUBLIC_VOLUMES", "").split(os.pathsep):
        cleaned = item.strip()
        if cleaned.startswith("/"):
            mounts.append(Path(cleaned))
    for mount in mounts:
        if os.path.ismount(mount) and (dev := _stat_dev(mount)) is not None:
            devs.add(dev)
    return devs


def _normalize_media_paths(
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> list[str]:
    if isinstance(paths, (str, os.PathLike)):
        return [os.fspath(paths)]
    out: list[str] = []
    for item in paths:
        if not isinstance(item, (str, os.PathLike)):
            raise TypeError(f"media path must be str or PathLike, got {type(item).__name__}")
        out.append(os.fspath(item))
    return out


def _is_placeholder_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    low = s.lower()
    if any(marker in low for marker in _TEMPLATE_MARKERS):
        return True
    return len(s) >= 8 and s.startswith("<") and s.endswith(">")


def _contains_template_placeholders(obj: dict) -> bool:
    if _is_placeholder_text(obj.get("exam_context")) or _is_placeholder_text(obj.get("summary")):
        return True
    reg_obs = obj.get("region_observations")
    if isinstance(reg_obs, dict) and any(_is_placeholder_text(v) for v in reg_obs.values()):
        return True
    for list_key in (
        "voluntary_movement_confounds",
        "movement_confounds_and_mimics",
        "differential_considerations",
    ):
        items = obj.get(list_key)
        if isinstance(items, list) and any(_is_placeholder_text(v) for v in items):
            return True
    return False


def assert_cloud_egress_safe(*paths: str | os.PathLike[str]) -> None:
    """Layer-2 storage-location/device guard for cloud VLM egress.

    Blocks untrusted mount devices, /Volumes paths, disk-image containers,
    playlists, and protocol URIs. This guard checks filesystem provenance only
    and cannot inspect video pixels for PHI; pair it with
    ``assert_public_dir_and_attestation()``.
    """
    if not paths:
        raise RuntimeError("PHI cloud-egress airlock blocked: source_paths required for gemini.")
    trusted_devs = _trusted_egress_devs()
    allowed_volumes = _allowed_volume_names()
    for raw in paths:
        try:
            raw_str = os.fspath(raw)
        except (TypeError, ValueError):
            raise RuntimeError("PHI cloud-egress airlock blocked: invalid media path type.") from None
        if not isinstance(raw_str, str):
            raise RuntimeError("PHI cloud-egress airlock blocked: media path must be str.")
        if "\x00" in raw_str:
            raise RuntimeError("PHI cloud-egress airlock blocked: NUL byte in media path.")
        if not raw_str or not raw_str.strip():
            raise RuntimeError("PHI cloud-egress airlock blocked: empty media path.")
        stripped_raw = raw_str.strip()
        if "://" in stripped_raw or _URLISH_PREFIX_RE.match(stripped_raw):
            raise RuntimeError(
                f"PHI cloud-egress airlock blocked '{raw}': URL/protocol-style media "
                "paths are not allowed; pass a plain filesystem path."
            )
        p = Path(raw_str).expanduser()
        abs_p = p if p.is_absolute() else (Path.cwd() / p)
        try:
            resolved_p = abs_p.resolve(strict=False)
        except (OSError, RuntimeError):
            raise RuntimeError(
                f"PHI cloud-egress airlock blocked '{raw}': path could not be safely resolved."
            ) from None

        for cand in (p, abs_p, resolved_p):
            for part in cand.parts:
                norm_part = unicodedata.normalize("NFKC", part).casefold()
                if norm_part.endswith(_PROTECTED_ARCHIVE_SUFFIXES):
                    raise RuntimeError(
                        f"PHI cloud-egress airlock blocked '{raw}': disk-image container "
                        f"'{part}' cannot be sent to a non-BAA cloud VLM. Use --vlm "
                        "local-qwen3-vl or --vlm local-qwen4-moe instead."
                    )
                if norm_part.endswith(_BLOCKED_PLAYLIST_SUFFIXES):
                    raise RuntimeError(
                        f"PHI cloud-egress airlock blocked '{raw}': playlist/reference container "
                        f"'{part}' cannot be sent to a non-BAA cloud VLM."
                    )

        resolved_vol = _volume_name_under_root(resolved_p)
        if (
            resolved_vol is not None
            and unicodedata.normalize("NFKC", resolved_vol).casefold() not in allowed_volumes
        ):
            raise RuntimeError(
                f"PHI cloud-egress airlock blocked '{raw}': mounted volume "
                f"'{resolved_vol}' is treated as protected clinical media and cannot "
                "be sent to a non-BAA cloud VLM. Use --vlm local-qwen3-vl or "
                "--vlm local-qwen4-moe instead, or add the volume name to "
                "AIMS_RULER_PUBLIC_VOLUMES if it holds only public, non-PHI media."
            )

        abs_vol = _volume_name_under_root(abs_p)
        if (
            abs_vol is not None
            and unicodedata.normalize("NFKC", abs_vol).casefold() not in allowed_volumes
            and not _is_boot_root_symlink(abs_vol)
        ):
            raise RuntimeError(
                f"PHI cloud-egress airlock blocked '{raw}': mounted volume "
                f"'{abs_vol}' is treated as protected clinical media and cannot "
                "be sent to a non-BAA cloud VLM. Use --vlm local-qwen3-vl or "
                "--vlm local-qwen4-moe instead, or add the volume name to "
                "AIMS_RULER_PUBLIC_VOLUMES if it holds only public, non-PHI media."
            )

        for cand in (abs_p, resolved_p):
            probe = cand
            while not os.path.exists(probe) and probe != probe.parent:
                probe = probe.parent
            try:
                probe_devs = {probe.stat().st_dev}
                if probe.is_symlink():
                    probe_devs.add(probe.lstat().st_dev)
            except OSError:
                raise RuntimeError(
                    f"PHI cloud-egress airlock blocked '{raw}': could not verify mount device."
                ) from None
            if not probe_devs.issubset(trusted_devs):
                raise RuntimeError(
                    f"PHI cloud-egress airlock blocked '{raw}': resides on protected PHI volume "
                    "(not the boot volume or an allowlisted public volume)."
                )


def _extract_json_object(raw_text: str) -> dict:
    """Extract the right-most valid non-template JSON object (preferring REQUIRED_KEYS)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and not _contains_template_placeholders(obj):
            return obj
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    fallback: dict | None = None
    pos = text.rfind("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
            if isinstance(obj, dict) and not _contains_template_placeholders(obj):
                has_confounds = (
                    "movement_confounds_and_mimics" in obj
                    or "differential_considerations" in obj
                )
                core_keys = (
                    "exam_context",
                    "region_observations",
                    "voluntary_movement_confounds",
                )
                if has_confounds and all(k in obj for k in core_keys):
                    return obj
                if fallback is None:
                    fallback = obj
        except json.JSONDecodeError:
            pass
        pos = text.rfind("{", 0, pos)

    if fallback is not None:
        return fallback
    raise ValueError(f"VLM output did not contain a valid non-template JSON object: {text[:240]}")


def validate_vlm_output(raw_text: str, analysis: ClipAnalysis) -> dict:
    """Validate VLM JSON and hard-lock Stage-1 ``not_visible`` visibility gates."""
    parsed = _extract_json_object(raw_text)
    if (
        "movement_confounds_and_mimics" not in parsed
        and "differential_considerations" in parsed
    ):
        parsed["movement_confounds_and_mimics"] = parsed.pop("differential_considerations")
    for k in REQUIRED_KEYS:
        if k not in parsed:
            raise ValueError(f"VLM output missing required key: {k}")
    if _contains_template_placeholders(parsed):
        raise ValueError("VLM output echoed unreplaced prompt template placeholders")
    if not isinstance(parsed["exam_context"], str) or not parsed["exam_context"].strip():
        raise ValueError("exam_context must be a non-empty string")
    if not isinstance(parsed["region_observations"], dict):
        raise ValueError("region_observations must be a dict")
    for list_key in ("voluntary_movement_confounds", "movement_confounds_and_mimics"):
        if not isinstance(parsed[list_key], list):
            raise ValueError(f"{list_key} must be a list")

    locked_regions: dict[str, str] = {}
    for reg in AIMS_REGIONS:
        r_state = analysis.regions.get(reg)
        if r_state is None or r_state.status != "ok":
            locked_regions[reg] = "not_visible (enforced by kinematic visibility gate)"
        else:
            locked_regions[reg] = str(parsed["region_observations"].get(reg, "unclear"))

    parsed["region_observations"] = locked_regions
    parsed["diagnostic_disclaimer"] = analysis.diagnostic_disclaimer
    return parsed


def _run_gemini(prompt: str, image_paths: Sequence[str], timeout_s: int = 90) -> str:
    key = _get_gemini_api_key()
    parts: list[dict] = [{"text": prompt}]
    for p in image_paths:
        b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    req.add_unredirected_header("x-goog-api-key", key)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates")
    raw_parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [p.get("text", "") for p in raw_parts if not p.get("thought")]
    if not text_parts:
        text_parts = [p.get("text", "") for p in raw_parts]
    return "\n".join(text_parts).strip()


def _run_openai(prompt: str, image_paths: Sequence[str], timeout_s: int = 90) -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in environment.")
    content: list[dict] = [{"type": "text", "text": prompt}]
    for p in image_paths:
        b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )
    payload: dict = {
        "model": OPENAI_MODEL,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    if not OPENAI_MODEL.startswith(("o1", "o3", "o4", "gpt-5")):
        payload["temperature"] = 0.1
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError("OpenAI returned no choices")
    return str(choices[0].get("message", {}).get("content") or "").strip()


def _download_hf_file(repo: str, filename: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    fd, part_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    print(f"Downloading {repo}/{filename} -> {dest}", file=sys.stderr)
    try:
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-o", part_name, url],
            check=True,
        )
        os.replace(part_name, dest)
    except BaseException:
        if os.path.exists(part_name):
            os.unlink(part_name)
        raise
    return dest


def _resolve_local_preset(preset_name: str) -> tuple[Path, Path]:
    spec = LOCAL_PRESETS[preset_name]
    preset_dir = MODEL_CACHE_DIR / preset_name
    local_models = [
        _download_hf_file(spec["repo"], f, preset_dir / Path(f).name)
        for f in spec["model_files"]
    ]
    local_mmproj = _download_hf_file(
        spec["repo"], spec["mmproj_file"], preset_dir / Path(spec["mmproj_file"]).name
    )
    return local_models[0], local_mmproj


def _run_llama_mtmd(
    preset_name: str, prompt: str, image_paths: Sequence[str], timeout_s: int = 240
) -> str:
    cli = shutil.which("llama-mtmd-cli")
    if not cli:
        raise RuntimeError("llama-mtmd-cli not found on PATH (brew install llama.cpp).")
    model_path, mmproj_path = _resolve_local_preset(preset_name)
    with contextlib.ExitStack() as stack:
        cli_image_paths: list[str] = []
        if any("," in str(p) for p in image_paths):
            tmp_base: str | None = None
            first_parent = Path(image_paths[0]).resolve().parent
            if (
                "," not in str(first_parent)
                and os.path.isdir(first_parent)
                and os.access(first_parent, os.W_OK)
            ):
                tmp_base = str(first_parent)
            elif "," in tempfile.gettempdir():
                for fallback in ("/tmp", "/var/tmp"):
                    if os.path.isdir(fallback) and os.access(fallback, os.W_OK):
                        tmp_base = fallback
                        break
            stage_dir = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="aims_mtmd_", dir=tmp_base)
                )
            )
            if "," in str(stage_dir):
                raise RuntimeError(
                    "Cannot stage images for llama-mtmd-cli: temp directory path contains ','."
                )
            for idx, p in enumerate(image_paths):
                orig = Path(p)
                src = orig.resolve()
                raw_suffix = orig.suffix or src.suffix
                safe_suffix = raw_suffix.split(",", 1)[0] if "," in raw_suffix else raw_suffix
                staged = stage_dir / f"sheet_{idx}{'' if safe_suffix == '.' else safe_suffix}"
                try:
                    staged.symlink_to(src)
                except OSError:
                    if src.stat().st_dev != stage_dir.stat().st_dev:
                        raise RuntimeError(
                            "Cannot stage comma-containing image path across devices without "
                            "symlink support (refusing to copy pixels off source volume)."
                        ) from None
                    shutil.copy2(src, staged)
                cli_image_paths.append(str(staged))
        else:
            cli_image_paths = [str(p) for p in image_paths]
        cmd = [
            cli,
            "-m", str(model_path),
            "--mmproj", str(mmproj_path),
            "-ngl", "99",
            "-c", "8192",
            "--temp", "0.1",
            "-n", "900",
            "--image", ",".join(cli_image_paths),
            "-p", prompt,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"llama-mtmd-cli failed ({res.returncode}): {res.stderr[-500:]}")
    out = res.stdout.strip()
    idx = out.rfind(prompt)
    if idx != -1:
        out = out[idx + len(prompt) :].strip()
    else:
        anchor = 'For any region listed in not_visible_regions, you MUST write "not_visible".'
        a_idx = out.rfind(anchor)
        if a_idx != -1:
            out = out[a_idx + len(anchor) :].strip()
    return out


def run_vlm_observer(
    backend: str,
    analysis: ClipAnalysis,
    image_paths: Sequence[str],
    source_paths: Sequence[str] = (),
    *,
    attested_public_non_phi: bool = False,
) -> dict:
    """Run the selected Stage-2 VLM observer and return validated JSON."""
    image_paths = _normalize_media_paths(image_paths)
    if not image_paths:
        return {"ok": False, "backend": backend, "error": "no burst contact sheets supplied"}

    prompt = build_observer_prompt(analysis)
    if backend in ("gemini", "openai"):
        src_list = _normalize_media_paths(source_paths)
        if not src_list:
            raise RuntimeError(
                f"PHI cloud-egress airlock blocked: {backend} requires explicit source_paths provenance."
            )
        assert_cloud_egress_safe(*src_list, *image_paths)
        assert_public_dir_and_attestation(
            *src_list,
            attested_public_non_phi=attested_public_non_phi,
        )
        if backend == "gemini":
            raw = _run_gemini(prompt, image_paths)
            model_label = GEMINI_MODEL
        else:
            raw = _run_openai(prompt, image_paths)
            model_label = OPENAI_MODEL
        validated = validate_vlm_output(raw, analysis)
        return {"ok": True, "backend": f"{backend} ({model_label})", "observation": validated}

    if backend in LOCAL_PRESETS:
        raw = _run_llama_mtmd(backend, prompt, image_paths)
        validated = validate_vlm_output(raw, analysis)
        return {"ok": True, "backend": backend, "observation": validated}

    raise ValueError(f"unknown VLM backend: {backend}")
