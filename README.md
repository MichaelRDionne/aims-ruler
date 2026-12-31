# aims-ruler

Quantify irregular movement across the seven AIMS anatomical domains (Items 1–7) from a movement-exam video, with explicit refusal gates for off-camera regions, hard edits, and rhythmic tremor.

Sibling to [`tremor-ruler`](https://github.com/MichaelRDionne/tremor-ruler), which intentionally refuses irregular movements like chorea and tardive dyskinesia (TD) because FFT assumes rhythmicity. `aims-ruler` tackles the opposite problem—and explains why dropping raw video into a 2-FPS vision-language model (VLM) is not a safe substitute for a movement exam.

## Why naive VLM video analysis fails on TD

1. **The 2-FPS sampling trap (Nyquist aliasing):** Default VLM video ingestion typically samples ~1–2 frames per second. Brief lip puckers, lateral jaw shifts, and finger flicks vanish between 0.5-second snapshots, and a 4–6 Hz rhythmic parkinsonian tremor aliases into random-looking positions that mimic irregular dyskinesia.
2. **Off-camera hallucinations:** Asking a VLM to fill out AIMS Items 1–7 invites it to invent `0` or `"normal"` for feet, hands, or intraoral tongue movements that were never in the frame or required an open-mouth view.
3. **Hard cuts and fades:** Edited before/after clinical clips contain jump cuts and dip-to-black transitions that produce massive fake velocity spikes if left unmasked.
4. **Screening vs. diagnosis:** Video alone can only describe phenomenology. A TD diagnosis requires dopamine-receptor blocking agent (DRBA) exposure history and clinician exclusion of mimics (parkinsonian tremor, akathisia, edentulous chewing, bruxism, tics, speech co-movement).

## How it works

```text
video (>=20 fps, >=5 s active)
  └─ Stage 1 — Local full-FPS kinematics (MediaPipe Face 52-blendshape + Pose)
       ├─ Pose-guided 256×256 head-ROI fallback when full-frame face drops out
       ├─ Pixel-accurate distance scaling (aspect-ratio invariant IOD / shoulder width)
       ├─ Consistent pose joint sets (never mixes partial/alternating limb subsets)
       ├─ Hard-cut & dip-to-black luma masking (independent clean-run filtering & PSD)
       ├─ Long-gap (>0.5 s) NaN dropout masking (never leaks interpolation ramps)
       ├─ Strict visibility gate: <70% tracked -> not_visible (no fabricated tongueOut 0.0)
       ├─ 1/f log-log background + spectral entropy -> rhythmic tremor flag
       └─ Peak-burst selector -> top-k 3.0 s windows
  └─ Stage 2 — Optional sampled-frame VLM observer (6×4 header-labeled contact sheet)
       ├─ gemini (cloud frontier, public non-PHI nonclinical research only; header API key)
       ├─ local-qwen3-vl (local inference after download via llama-mtmd-cli, ~6.3 GB)
       ├─ local-qwen4-moe (local inference after download via llama-mtmd-cli, ~36 GB MoE)
       └─ Fail-closed JSON validator: strips prompt echo, rejects placeholders, locks not_visible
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

The `gemini` backend reads `GEMINI_API_KEY` from the environment (or the macOS Keychain item `gemini-api` on Darwin) and transmits it via the `x-goog-api-key` header (never in the URL). It is strictly for **public, non-PHI, nonclinical research only** — never send identifiable patient videos or use it for clinical decision-making.

### Cloud-egress airlock (fail-closed by default)

Before any frame reaches the `gemini` backend, `assert_cloud_egress_safe()` rejects FFmpeg/OpenCV protocol URIs (`file://`, `concat:`, `subfile,`), resolves every source path (including symlink targets, nearest-existing-ancestor mount device IDs, macOS `/System/Volumes/Data/Volumes/*` firmlinks, reference playlists `.ffconcat`/`.m3u`/`.m3u8`, and disk-image containers `.sparsebundle`, `.sparseimage`, `.dmg`, `.hc`, `.tc`, `.img`, `.iso`), and **refuses any device other than the local boot/Data/home/`/tmp` volume or an explicitly allowlisted public volume**.

On macOS, external and encrypted drives mounted under `/Volumes` are refused the moment they mount, with no configuration and no drive name in source control. On Linux (where removable drives mount under `/media` or `/run/media`), separate mount devices are likewise refused by the trusted-device check; use `--vlm local-qwen3-vl` or `--vlm local-qwen4-moe` for any clinical media.

If a mounted volume holds only public, non-PHI media, allowlist it by `/Volumes` name or absolute mount path:

```bash
export AIMS_RULER_PUBLIC_VOLUMES="Public Research Clips"   # os.pathsep-separated names or /abs/mount/paths
```

Clips kept inside the repository's gitignored cache are unaffected.

## Tests

```bash
python -m pytest tests/ -v
```

43 deterministic unit tests cover stationary baseline, irregular choreoathetoid bursts, pure 5.0 Hz sinusoidal tremor, hard scene-cut masking, independent-run long-gap dropout masking (zero motion across stationary sides), off-camera `not_visible` gating, missing `tongueOut` returning `NaN` with an explicit 52-blendshape unsupported reason, consistent pose joint sets, damped geometric-mean comparison (no noise-blip inversion), FPS-mismatch refusal, short/low-FPS/untracked refusal gates, `<3`-shared-region refusal, adjacent peak-burst windows, partial contact-sheet uniform tile shape, Welch PSD resolution preservation across short tail runs, sub-64-frame multi-cut clips, and long-run anchor capping with `effective_tremor_band_hz` reporting, pixel aspect-ratio invariance, `face_roi_fraction` and `tracking_mode_warning` JSON provenance, prompt-echo and placeholder rejection, `x-goog-api-key` header transport, PHI cloud-egress airlock (trusted-device allowlist including Linux `/tmp` `tmpfs` without trusting `TMPDIR` + unallowlisted `/Volumes` + `/System/Volumes/Data/Volumes/*` firmlinks + `file://`/`concat:`/`subfile,` URI blocking + `.ffconcat`/`.m3u8`/`.hc`/`.sparsebundle` containers + NUL-byte/`bytes` rejection + timestamp-colon filename compatibility + boot-volume symlink exception + ancestor `st_dev` check + real-host macOS Data-volume non-poisoning + symlink resolution + required `source_paths` + full `/Volumes/<name>` allowlist round-trip), pre-extraction CLI exit-`2` refusal for both baseline and followup, comma-safe `llama-mtmd-cli` image staging (including `TMPDIR`/suffix sanitization and cross-device no-copy refusal), quiescent CLI `--vlm` skip reporting, and fail-closed VLM `not_visible` locking.

## Validation run (`n=6` public clinical-trial pairs — hardened v0.1.2)

Evaluated locally (videos and burst sheets strictly gitignored and never committed) on 6 publicly available baseline vs. post-treatment clinical-trial video pairs (`12` clips, blinded central-rater AIMS totals, edited `282×498 @ 24–30 fps` streams). Note: `item_4_tongue_proxy` is intentionally excluded (`not_visible`) because MediaPipe's standard 52-blendshape model does not ship a `tongueOut` channel.

| Pair | AIMS (pre → post) | AIMS % | Shared regions | Kinematic Δ % | Cuts masked (pre, post) |
| --- | --- | ---: | :---: | ---: | :---: |
| Pair 1 | 14 → 7 | -50.0% | 5/7 | **-19.0%** | (5, 1) |
| Pair 2 | 12 → 4 | -66.7% | 4/7 | **-38.8%** | (1, 1) |
| Pair 3 | 9 → 1 | -88.9% | 4/7 | **-21.4%** | (1, 1) |
| Pair 4 | 12 → 11 | -8.3% | 0/7 | *refused (<3 shared)* | (1, 1) |
| Pair 5 | 6 → 3 | -50.0% | 0/7 | *refused (<3 shared)* | (2, 0) |
| Pair 6 | 5 → 2 | -60.0% | 3/7 | **-26.0%** | (2, 2) |

**What this actually showed (honest findings):**

1. **Directional agreement on substantial-improvement pairs:** All `4/4` accepted pairs with `>=50%` AIMS reduction moved in the same direction (`-19.0%`, `-38.8%`, `-21.4%`, `-26.0%`) under the damped geometric-mean estimator, 1.0 s streak-based pose-guided head-ROI hysteresis, and strict consistent-joint visibility. Both Pair 4 (near-null `-1 pt`, `0/7` shared; previously `+89.1%` at `3/7` shared under v0.1.1 and now refused by a 0.2-point margin at `69.8%` follow-up face tracking vs. the `70%` gate) and Pair 5 (`0/7` shared) were refused on the low-resolution `282×498` source stream — illustrating why low-resolution edited clips cannot substitute for standardized unedited `>=1080p` exam footage. Note that no accepted pair tests a null or worsening direction (this table reflects directional agreement on improvers only, not specificity), and accepted-pair magnitudes shifted by up to 9 points (`-10.0%` → `-19.0%`) between v0.1.1 and v0.1.2 from the tracking-mode change alone.
2. **Real-world bugs caught by inspecting burst sheets:** Early pre-v0.1.1 extraction mixed intermittent `HandLandmarker` fingertip-spread units with `PoseLandmarker` wrist distance (producing a spurious `+829.8%` spike on Pair 5) and missed dip-to-black crossfades. Removing the frame-by-frame unit mix and adding `luma < 22` transition masking moved Pair 5 from `+793.2%` to `-16.5%` in that early prototype, before `v0.1.1+` consistent-joint visibility gating cleanly refused Pair 5 at `0/7` shared regions.
3. **Stage-2 VLM comparison (same `6×4` peak-burst contact sheet, Apple M4 Max 128 GB):**
   - `gemini-4-neon` (cloud frontier, non-PHI only, **20.6s**): grounded frame-by-frame descriptions with exact timestamps, flagged the standing transition and closed-mouth intraoral tongue limitation, and accurately noted non-rhythmic arm abduction/wrist rotation.
   - `local-qwen3-vl` (`Qwen3-VL-8B-Instruct-UD-Q4_K_XL` via `llama-mtmd-cli`, **10.3s offline**): produced valid locked JSON after tightening prompt placeholders, but hallucinated `"slight rhythmic"` phrasing despite `rhythmic_tremor_flag: false` and missed the prominent arm abduction. For subtle local PHI work, upgrade to `local-qwen4-moe` (35B MoE, 3B active) rather than relying on an 8B quant alone.

## Limits, stated plainly

- **Not a medical device; no diagnostic claims.** Outputs movement metrics and structured observation drafts for clinician review only.
- **Tongue channel unavailable (`not_visible`):** MediaPipe's standard 52-blendshape model has no `tongueOut` label; resting intraoral vermicular tongue movement and external protrusion require a direct exam or a dedicated tongue-tracking model.
- **Source-video confounds:** Low-resolution (`282×498`), multi-cut, and subtitled promotional/educational clips reduce landmark tracking reliability and can leak text to Stage-2 VLMs; prospective evaluation requires unedited, un-subtitled ≥1080p @ 30–60 fps standardized exam footage.
- **Public repo boundary:** Zero patient videos, frames, names, or copyrighted assets are included in this repository.

MIT license.
