# v2 validation matrix

The migration separates checks that can run on the current Windows/no-CUDA machine from checks that require Ubuntu or an NVIDIA GPU.

## Local Windows / no CUDA

These checks are executable in the current workspace:

- Python compile checks for `env/`, `verifier/`, `tools/`, `sim-audit/` and tests;
- Ruff lint for all Python modules;
- pytest for configuration, grading, session isolation and import boundaries;
- OpenUSD stage validation with `pxr`;
- Newton CPU USD import and solver step;
- Newton CPU free-slide friction probe and deterministic repeat probe;
- `uv lock` resolution for Linux x86_64 and Windows AMD64.

## Ubuntu 22.04 / CPU

Run on the second machine:

```bash
sudo apt update && sudo apt install -y ffmpeg
uv sync --frozen
uv run python -m verifier.probes --device cpu
uv run pytest -m integration
```

Expected: USD imports, finite state, free-slide relative error below 10%, deterministic repeat delta below `1e-5`.

## Ubuntu 22.04 / CUDA

Run on a local or cloud NVIDIA GPU:

```bash
uv sync --frozen
uv run python -m verifier.probes --device cuda:0
uv run python run_calibration.py --device cuda:0
uv run python run_trials.py --model <model> --base-url <url> --seeds 10 11 12
```

Validate:

- MJWarp launch without Kit;
- CUDA graph/determinism mode;
- contact and constraint capacities (`njmax`, `nconmax`);
- oracle 5/5 and both negative controls 5/5;
- Warp GL and optional OVRTX frame capture;
- paused and realtime clock pacing;
- no hidden parameter leakage in observations or traces.

## Deliberately unsupported locally

The current machine has no NVIDIA driver/CUDA device, so GPU solver execution, CUDA graph capture, OVRTX rendering and full Isaac Lab calibration are not claimed as locally verified. They remain required release gates on Ubuntu/CUDA.
