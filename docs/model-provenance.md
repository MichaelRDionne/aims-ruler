# Model Provenance

This file documents the default public model identifiers configured in `aims-ruler` `v0.1.3` and separates them from earlier exploratory runs.

## Configured Default Backends (`v0.1.3`)

| Backend | Env Override | Default Model ID | Status |
| --- | --- | --- | --- |
| `gemini` | `AIMS_RULER_GEMINI_MODEL` | `gemini-2.5-pro` | GA default; requires `AIMS_RULER_PUBLIC_DIRS` + `--attest-public-non-phi` |
| `openai` | `AIMS_RULER_OPENAI_MODEL` | `gpt-4.1` | GA default; requires `AIMS_RULER_PUBLIC_DIRS` + `--attest-public-non-phi` |
| `local-qwen3-vl` | — | `unsloth/Qwen3-VL-8B-Instruct-GGUF` (`UD-Q4_K_XL` + `mmproj-BF16`) | Benchmarked locally (`10.3s` on Apple M4 Max; hallucinated slight rhythmic phrasing on burst sheet) |
| `local-qwen4-moe` | — | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` + `mmproj-BF16`) | Optional preset, **unbenchmarked** in this repository |

## Historical Exploratory Run Note

The `v0.1.2` exploratory cloud-VLM burst-sheet comparison (`20.6s`, single public non-PHI contact sheet) was originally executed on an internal/preview Gemini endpoint prior to pinning the repository default to the GA `gemini-2.5-pro` identifier. No live `openai` or `gemini-2.5-pro` quantitative benchmark table is claimed in `v0.1.3`.
