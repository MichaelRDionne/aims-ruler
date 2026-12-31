# Security Policy

## Scope

`aims-ruler` is an experimental movement-analysis research tool. It is **not** a medical device and makes **no** diagnostic claims.

## Data Handling

- Do **not** commit videos, extracted frames, or personally identifying information to this repository or to issues/pull requests.
- Keep patient or copyrighted evaluation footage strictly local and gitignored.
- Local Stage-1 kinematics (`MediaPipe` + `OpenCV`) and local Stage-2 VLMs (`llama.cpp`) perform zero network egress after model weights are cached. For local-VLM runs on protected media, set `TMPDIR` to a directory on the encrypted volume so extracted burst contact sheets never touch the boot disk; comma-safe staging refuses cross-device pixel copies if symlink creation fails.
- **Network egress surfaces:**
  - First-run model caching downloads official MediaPipe `.task` files from `storage.googleapis.com` into `~/.cache/aims-ruler/` and (only when `--vlm local-*` is invoked without cached weights) downloads GGUF weights from `huggingface.co` into `~/.cache/aims-ruler/models/`.
  - Optional `--vlm gemini` sends extracted JPEG peak-burst contact sheets to `generativelanguage.googleapis.com` via the `x-goog-api-key` header. It is strictly for public, non-PHI research media and is guarded by a fail-closed trusted-device cloud-egress airlock that rejects FFmpeg/OpenCV protocol URIs (`file://`, `concat:`, `subfile,`), reference playlists (`.ffconcat`, `.m3u`, `.m3u8`), disk-image containers (`.sparsebundle`, `.sparseimage`, `.dmg`, `.hc`, `.tc`, `.img`, `.iso`), and any device other than the boot/Data/home/`/tmp` volume or an explicitly allowlisted public volume in `AIMS_RULER_PUBLIC_VOLUMES` (`/Volumes` name or absolute mount path).

## Reporting Vulnerabilities

Please open a private GitHub security advisory on this repository for any security or privacy issue.
