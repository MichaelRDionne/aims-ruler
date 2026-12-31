# Security Policy

## Scope

`aims-ruler` is an experimental movement-analysis research tool. It is **not** a medical device and makes **no** diagnostic claims.

## Data Handling

- Do **not** commit videos, extracted frames, or personally identifying information to this repository or to issues/pull requests.
- Keep patient or copyrighted evaluation footage strictly local and gitignored.
- Local Stage-1 kinematics (`MediaPipe` + `OpenCV`) and local Stage-2 VLMs (`llama.cpp`) perform zero network egress after model weights are cached. For local-VLM runs on protected media, set `TMPDIR` to a directory on the encrypted volume so extracted burst contact sheets never touch the boot disk; comma-safe staging refuses cross-device pixel copies if symlink creation fails.
- **Network egress surfaces:**
  - First-run model caching downloads official MediaPipe `.task` files from `storage.googleapis.com` into `~/.cache/aims-ruler/` and (only when `--vlm local-*` is invoked without cached weights) downloads GGUF weights from `huggingface.co` into `~/.cache/aims-ruler/models/`.
  - Optional `--vlm gemini` (default `gemini-2.5-pro`) and `--vlm openai` (default `gpt-4.1`) send extracted JPEG peak-burst contact sheets to `generativelanguage.googleapis.com` (`x-goog-api-key` header) or `api.openai.com` (`Authorization: Bearer` header). Both backends are strictly for public, non-PHI research media and require **two** independent guards: (1) `AIMS_RULER_PUBLIC_DIRS` + `--attest-public-non-phi` opt-in attestation (blocks even `~/Downloads` unless allowlisted and attested) and (2) the storage-location/device guard rejecting FFmpeg/OpenCV protocol URIs (`file://`, `concat:`, `subfile,`), reference playlists (`.ffconcat`, `.m3u`, `.m3u8`), disk-image containers (`.sparsebundle`, `.sparseimage`, `.dmg`, `.hc`, `.tc`, `.img`, `.iso`), and any device other than the boot/Data/home/`/tmp` volume or an explicitly allowlisted public volume in `AIMS_RULER_PUBLIC_VOLUMES`. Note: filesystem guards cannot inspect video pixels for PHI.

## Reporting Vulnerabilities

Please open a private GitHub security advisory on this repository for any security or privacy issue.
