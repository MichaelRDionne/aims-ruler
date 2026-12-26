# aims-ruler

Quantify irregular movement across the seven AIMS anatomical domains (Items 1–7) from a movement-exam video, with explicit refusal gates for off-camera regions, hard edits, and rhythmic tremor.

Sibling to [`tremor-ruler`](https://github.com/MichaelRDionne/tremor-ruler), which intentionally refuses irregular movements like chorea and tardive dyskinesia (TD) because FFT assumes rhythmicity. `aims-ruler` tackles the opposite problem—and explains why dropping raw video into a 2-FPS vision-language model (VLM) is not a safe substitute for a movement exam.

## Why naive VLM video analysis fails on TD

1. **The 2-FPS sampling trap (Nyquist aliasing):** General video VLMs sample ~2 frames per second. Brief lip puckers, lateral jaw shifts, and finger flicks vanish between 0.5-second snapshots, and a 4–6 Hz rhythmic parkinsonian tremor aliases into random-looking positions that mimic irregular dyskinesia.
2. **Off-camera hallucinations:** Asking a VLM to fill out AIMS Items 1–7 invites it to invent `0` or `"normal"` for feet, hands, or intraoral tongue movements that were never in the frame or required an open-mouth view.
3. **Hard cuts and fades:** Edited before/after clinical clips contain jump cuts and dip-to-black transitions that produce massive fake velocity spikes if left unmasked.
4. **Screening vs. diagnosis:** Video alone can only describe phenomenology. A TD diagnosis requires dopamine-receptor blocking agent (DRBA) exposure history and clinician exclusion of mimics (parkinsonian tremor, akathisia, edentulous chewing, bruxism, tics, speech co-movement).

## How it works

```text
video (>=20 fps, >=5 s active)
  └─ Stage 1 — Local full-FPS kinematics (MediaPipe Face 52-blendshape + Pose)
       ├─ Hard-cut & dip-to-black luma masking (zero-centers shots before filtering)
       ├─ Scale-normalized traces (inter-ocular distance / shoulder width)
       ├─ Strict visibility gate: <70% tracked -> not_visible (never coerced to 0)
       ├─ 1/f log-log background + spectral entropy -> rhythmic tremor flag
       └─ Peak-burst selector -> top-k 3.0 s windows
  └─ Stage 2 — Optional high-FPS burst VLM observer (6×4 timestamped contact sheet)
       ├─ gemini (cloud frontier, public/non-PHI clips only)
       ├─ local-qwen3-vl (100% offline llama-mtmd-cli, ~6.3 GB)
       ├─ local-qwen4-moe (100% offline llama-mtmd-cli, ~36 GB MoE, 3B active)
       └─ Fail-closed JSON validator: hard-locks Stage-1 not_visible regions
```

## Install

The kinematic signal core and tests require only `numpy` and `scipy`:

```bash
pip install -r requirements.txt
```

Video extraction requires MediaPipe and OpenCV (Python 3.11/3.12):

```bash
pip install -r requirements-video.txt
```

First video run downloads official MediaPipe `.task` models (~15 MB total) into `~/.cache/aims-ruler/`. Local Stage-2 VLMs require `llama-mtmd-cli` (`brew install llama.cpp`); weights are fetched on first run into `~/.cache/aims-ruler/models/`.

## Use

```bash
# Stage 1 only (100% local, zero network egress after model cache)
python analyze_aims.py clip.mp4
python compare_pair.py --baseline pre.mp4 --followup post.mp4 --json

# Stage 1 + Stage 2 high-FPS burst VLM observer
python analyze_aims.py clip.mp4 --vlm local-qwen3-vl --json   # offline / PHI-safe
python analyze_aims.py clip.mp4 --vlm local-qwen4-moe --json  # offline, 64GB+ RAM
python analyze_aims.py clip.mp4 --vlm gemini --json           # public/non-PHI only
```

The `gemini` backend reads `GEMINI_API_KEY` from the environment (or the macOS Keychain item `gemini-api` on Darwin). Never send identifiable patient videos to non-BAA cloud endpoints.

## Tests

```bash
python -m pytest tests/ -v
```

13 deterministic unit tests cover stationary baseline, irregular choreoathetoid bursts (must not trigger the tremor flag), pure 5.0 Hz sinusoidal tremor (flagged within ±0.4 Hz), hard scene-cut masking, off-camera `not_visible` gating, short/low-FPS/untracked refusal gates, peak-burst window selection, baseline-vs-followup comparison (improvement, near-null, zero-shared-region refusal), and fail-closed VLM `not_visible` locking.

## Initial validation run (`n=6` public clinical-trial pairs)

Evaluated locally (videos and burst sheets strictly gitignored and never committed) on 6 publicly available baseline vs. post-treatment clinical-trial video pairs (`12` clips, blinded central-rater AIMS totals, edited `282×498 @ 24–30 fps` streams):

| Pair | AIMS (pre → post) | AIMS % | Shared regions | Kinematic Δ % | Cuts masked (pre, post) |
| --- | --- | ---: | :---: | ---: | :---: |
| Pair 1 | 14 → 7 | -50.0% | 7/7 | **-17.0%** | (5, 1) |
| Pair 2 | 12 → 4 | -66.7% | 1/7 | +12.1% | (1, 1) |
| Pair 3 | 9 → 1 | -88.9% | 1/7 | **-32.4%** | (1, 1) |
| Pair 4 | 12 → 11 | -8.3% | 1/7 | +91.6% | (1, 1) |
| Pair 5 | 6 → 3 | -50.0% | 3/7 | **-16.5%** | (2, 0) |
| Pair 6 | 5 → 2 | -60.0% | 5/7 | **-65.3%** | (2, 2) |

**What this actually showed (two honest findings):**

1. **Multi-region agreement vs. 1/7-region under-sampling:** All `3/3` pairs with ≥3 mutually visible regions moved in the same direction as the blinded AIMS score (`-17.0%`, `-16.5%`, `-65.3%`). Where low `282×498` source resolution caused face/limb dropout (`shared = 1/7`), the visibility gate correctly refused 6 of 7 regions—leaving only trunk/neck sway, which cannot track orofacial or finger-level improvement.
2. **Real-world bugs caught by inspecting burst sheets:** Early extraction mixed intermittent `HandLandmarker` fingertip-spread units with `PoseLandmarker` wrist distance (producing a spurious `+829.8%` spike on Pair 5) and missed dip-to-black crossfades. Removing the frame-by-frame unit mix and adding luma `< 22` transition masking fixed Pair 5 from `+793.2%` to `-16.5%`.
3. **Stage-2 VLM comparison (same `6×4` peak-burst contact sheet, Apple M4 Max 128 GB):**
   - `gemini-4-neon` (cloud frontier, non-PHI only, **20.6s**): grounded frame-by-frame descriptions with exact timestamps, flagged the standing transition and closed-mouth intraoral tongue limitation, and accurately noted non-rhythmic arm abduction/wrist rotation.
   - `local-qwen3-vl` (`Qwen3-VL-8B-Instruct-UD-Q4_K_XL` via `llama-mtmd-cli`, **10.3s offline**): produced valid locked JSON after tightening prompt placeholders, but hallucinated `"slight rhythmic"` phrasing despite `rhythmic_tremor_flag: false` and missed the prominent arm abduction. For subtle local PHI work, upgrade to `local-qwen4-moe` (35B MoE, 3B active) rather than relying on an 8B quant alone.

## Limits, stated plainly

- **Not a medical device; no diagnostic claims.** Outputs movement metrics and structured observation drafts for clinician review only.
- **External tongue proxy only:** `tongueOut` tracks visible protrusion; resting intraoral vermicular tongue movement requires a direct open-mouth clinical exam.
- **Source-video confounds:** Low-resolution (`282×498`), multi-cut, and subtitled promotional/educational clips reduce landmark tracking reliability and can leak text to Stage-2 VLMs; prospective evaluation requires unedited, un-subtitled ≥1080p @ 30–60 fps standardized exam footage.
- **Public repo boundary:** Zero patient videos, frames, names, or copyrighted assets are included in this repository.

MIT license.
