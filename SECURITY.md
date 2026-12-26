# Security Policy

## Scope

`aims-ruler` is an experimental movement-analysis research tool. It is **not** a medical device and makes **no** diagnostic claims.

## Data Handling

- Do **not** commit videos, extracted frames, or personally identifying information to this repository or to issues/pull requests.
- Keep patient or copyrighted evaluation footage strictly local and gitignored.
- Local Stage-1 kinematics (`MediaPipe` + `OpenCV`) and local Stage-2 VLMs (`llama.cpp`) perform zero network egress after model weights are cached.

## Reporting Vulnerabilities

Please open a private GitHub security advisory on this repository for any security or privacy issue.
