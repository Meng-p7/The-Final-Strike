<p align="right">
  <img src="https://img.shields.io/badge/English-当前-blue" alt="English">
  <a href="README_CN.md"><img src="https://img.shields.io/badge/中文-切换-red" alt="Chinese"></a>
</p>

# The Final Strike

An isolated embodied physics benchmark for physical reasoning: agents use 3 probe pushes behind a boundary to infer hidden friction before one final curling-stone strike.

The v2 branch migrates the task to **OpenUSD + Isaac Lab 3.0 + Newton/MuJoCo Warp**. The default runtime is kit-less; standalone MuJoCo is retained only under `sim-audit/` for cross-simulator checks.

![cover.gif](cover.gif)

## Task

A fixed-base `i2rt_yam` arm uses a shallow U-groove pusher to perform a Push-and-Release strike. The agent gets **3 practice pushes** and **1 final push**. Hidden physical parameters vary by seed.

- Target centre: `(1.65, 0.0)` m; pass radius: `0.08` m.
- Red line: `x = 0.0` m. Any arm or pusher front-edge crossing is a foul.
- Agent interface: `env/curling_cli.py` only.
- Physics and grading: isolated under `verifier/`.

## v2 stack

| Component | Version |
| --- | --- |
| Isaac Lab | `3.0.0` |
| Newton | `1.6.1` |
| Warp | `1.17.0` |
| MuJoCo Warp | `3.12.0` |
| MuJoCo USD converter | `0.6.0` |
| Python | `3.12` |

The versions follow the Isaac Lab 3.0.0 GA manifest. Newer Newton or MuJoCo Warp releases are not mixed into this branch.

Canonical runtime assets live in [`assets/usd/the_final_strike`](assets/usd/the_final_strike). MJCF/STL inputs under [`assets/source`](assets/source) are retained for reproducible asset conversion.

## Setup

Ubuntu 22.04 with an NVIDIA GPU is recommended for the default CUDA path:

```bash
sudo apt update && sudo apt install -y ffmpeg
uv sync --frozen
```

`ffmpeg` is used only for MP4 encoding. The Python evaluator adds no rendering service dependency.

To rebuild the canonical USD asset after changing source geometry:

```bash
uv sync --frozen --extra assets
uv run python tools/build_usd_assets.py
```

## Clock and renderer modes

`paused` is the deterministic default: physics advances only while a push command is executing.

`realtime` paces the same Newton stepping loop to a monotonic wall clock during each push:

```bash
uv run python env/curling_cli.py init \
  --seed 42 --session-dir /tmp/tfs-session \
  --clock realtime --renderer warp_gl --device cuda:0
```

Renderer choices are independent from physics:

- `warp_gl`: lightweight Newton OpenGL capture for closed-loop control and RL;
- `warp_camera`: Newton Warp camera rendering;
- `ovrtx`: optional kit-less OVRTX photo-real rendering;
- `none`: headless physics without frame capture.

## Local calibration

```bash
uv run python run_calibration.py --device cuda:0
```

This runs the oracle and both negative controls across five seeds, writes `results/check-report.json`, and renders `results/cover.png`.

Physics-only regression probes can run without Isaac Lab on CPU:

```bash
uv run python -m verifier.probes --device cpu
```

## Run model trials

`run_trials.py` supports OpenAI-compatible Chat Completions APIs and Anthropic's native Messages API. Set the provider API key environment variable, then run:

```bash
export DEEPSEEK_API_KEY="..."
uv run python run_trials.py \
  --api-format openai \
  --model deepseek-flash \
  --base-url https://api.deepseek.com \
  --seeds 10 11 12 \
  --video-dir results/videos
```

Add `--viewer` to enable the Newton GL visualizer during each push. Video recording uses the selected renderer and fails the trial if a requested recording cannot be produced.

## Validation

See [`docs/validation.md`](docs/validation.md) for the Windows/Ubuntu/CUDA validation matrix and [`docs/v2-architecture.md`](docs/v2-architecture.md) for the migration design.
