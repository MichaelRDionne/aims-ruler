"""Stage-2 VLM observer for high-FPS peak-burst contact sheets.

Supports three backends:
  - ``gemini``: Cloud frontier VLM (``models/gemini-4-neon``) via GEMINI_API_KEY
    or macOS Keychain item ``gemini-api``. Public/non-PHI clips only.
  - ``local-qwen3-vl``: 100% offline ``unsloth/Qwen3-VL-8B-Instruct-GGUF``
    (UD-Q4_K_XL + mmproj-BF16, ~6.3 GB) via Homebrew ``llama-mtmd-cli``.
  - ``local-qwen4-moe``: 100% offline ``unsloth/Qwen4-35B-A3B-GGUF``
    (UD-Q4_K_M + mmproj-BF16, ~36 GB, 3B active MoE) via ``llama-mtmd-cli``.

Every response passes through ``validate_vlm_output()``, which strips markdown
fences, enforces JSON schema keys, attaches a non-diagnostic disclaimer, and
locks any Stage-1 ``not_visible`` region so the VLM cannot hallucinate findings
for off-camera anatomy.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Sequence

from aims_ruler.kinematics import AIMS_REGIONS, ClipAnalysis

MODEL_CACHE_DIR = Path.home() / ".cache" / "aims-ruler" / "models"
GEMINI_MODEL = "gemini-4-neon"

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
    "differential_considerations",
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
        "You are assisting a psychiatric clinician reviewing standardized movement-exam "
        "video burst grids (6x4 timestamped contact sheets sampled across peak motion windows). "
        "DO NOT diagnose tardive dyskinesia as a standalone fact. Describe ONLY observable "
        "phenomenology and voluntary/exam confounds.\n\n"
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
        '  "differential_considerations": ["<phenomenology-based differentials only>"],\n'
        '  "summary": "<1-2 sentences describing what visibly moved across the timestamps>"\n'
        "}\n"
        "For any region listed in not_visible_regions, you MUST write \"not_visible\"."
    )


def _extract_json_object(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"VLM output did not contain a JSON object: {text[:240]}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Parsed VLM JSON is not an object")
    return obj


def validate_vlm_output(raw_text: str, analysis: ClipAnalysis) -> dict:
    """Validate VLM JSON and hard-lock Stage-1 ``not_visible`` visibility gates."""
    parsed = _extract_json_object(raw_text)
    for k in REQUIRED_KEYS:
        if k not in parsed:
            raise ValueError(f"VLM output missing required key: {k}")
    if not isinstance(parsed["region_observations"], dict):
        raise ValueError("region_observations must be a dict")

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
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates")
    text_parts = [
        p.get("text", "") for p in candidates[0].get("content", {}).get("parts", [])
    ]
    return "\n".join(text_parts).strip()


def _download_hf_file(repo: str, filename: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {repo}/{filename} -> {dest}", file=sys.stderr)
    subprocess.run(
        ["curl", "-fL", "--retry", "3", "-o", str(part), url],
        check=True,
    )
    part.rename(dest)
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
    cmd = [
        cli,
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "-ngl", "99",
        "-c", "8192",
        "--temp", "0.1",
        "-n", "900",
        "--image", ",".join(str(p) for p in image_paths),
        "-p", prompt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"llama-mtmd-cli failed ({res.returncode}): {res.stderr[-500:]}")
    return res.stdout.strip()


def run_vlm_observer(
    backend: str,
    analysis: ClipAnalysis,
    image_paths: Sequence[str],
) -> dict:
    """Run the selected Stage-2 VLM observer and return validated JSON."""
    if not image_paths:
        return {"ok": False, "backend": backend, "error": "no burst contact sheets supplied"}

    prompt = build_observer_prompt(analysis)
    if backend == "gemini":
        raw = _run_gemini(prompt, image_paths)
        validated = validate_vlm_output(raw, analysis)
        return {"ok": True, "backend": f"gemini ({GEMINI_MODEL})", "observation": validated}

    if backend in LOCAL_PRESETS:
        raw = _run_llama_mtmd(backend, prompt, image_paths)
        validated = validate_vlm_output(raw, analysis)
        return {"ok": True, "backend": backend, "observation": validated}

    raise ValueError(f"unknown VLM backend: {backend}")
