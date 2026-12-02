<p align="right">
  <img src="https://img.shields.io/badge/English-当前-blue" alt="English">
  <a href="README_CN.md"><img src="https://img.shields.io/badge/中文-切换-red" alt="中文"></a>
</p>

# The Final Strike

An isolated MuJoCo benchmark for physical reasoning: agents use 3 probe pushes behind a boundary to infer hidden friction before one final curling-stone strike.

This task is a contributed benchmark problem for [http://agentfrontierlab.org/agents-physical-gaokao/](http://agentfrontierlab.org/agents-physical-gaokao/), and will be merged into the official repository upon review approval.

![cover.png](cover.png)

## Task

A fixed-base `i2rt_yam` arm uses a shallow U-groove pusher to perform a Push-and-Release strike. The agent gets **3 practice pushes** and **1 final push**. Hidden physical parameters vary by seed.

- Target centre: `(1.65, 0.0)` m; pass radius: `0.08` m.
- Red line: `x = 0.0` m. Any arm or pusher front-edge crossing is a foul.
- Agent interface: `env/curling_cli.py` only.
- Physics and grading: isolated under `verifier/`.

## Setup

```bash
sudo apt update && sudo apt install -y ffmpeg
uv sync
```

`ffmpeg` is used only for MP4 encoding; the Python evaluator adds no dependencies.

## Local calibration

```bash
uv run python run_calibration.py
```

This runs the oracle and both negative controls across five seeds, then writes `results/check-report.json`. The benchmark cover image is `cover.png` at the repository root.

## Run Model Trials

`run_trials.py` uses only the Python standard library and supports both OpenAI-compatible Chat Completions APIs and Anthropic's native Messages API. Set the provider's API key environment variable (`DEEPSEEK_API_KEY` / `OPENAI_API_KEY` for OpenAI-compatible providers, `ANTHROPIC_API_KEY` for Anthropic), then run:

```bash
export DEEPSEEK_API_KEY="..."
uv run python run_trials.py \
  --api-format openai \
  --model deepseek-flash \
  --base-url https://api.deepseek.com \
  --api-key "$DEEPSEEK_API_KEY" \
  --seeds 10 11 12 \
  --video-dir results/videos
```

Only `--base-url` and `--api-format` change between providers:

| Provider | `--base-url` | `--api-format` |
| :--- | :--- | :--- |
| DeepSeek | `https://api.deepseek.com` | `openai` (default) |
| OpenAI | `https://api.openai.com/v1` | `openai` |
| OpenAI-compatible relay | `https://<relay-host>/v1` | `openai` |
| Anthropic | `https://api.anthropic.com/v1` | `anthropic` |

`--api-format` defaults to `openai` and is detected automatically when `--base-url` points at `api.anthropic.com`; trailing slashes in `--base-url` are normalised. OpenAI-compatible providers use `POST /chat/completions` with Bearer authentication, while Anthropic uses `POST /messages` with `x-api-key` and `anthropic-version` headers. If `--api-key` is omitted, the script reads the selected provider's environment variable first, then `OPENAI_API_KEY`.

### Live viewer (optional)

Add `--viewer` to open a MuJoCo window while each push is simulated, so you can watch the arm and the stone during an API trial:

```bash
uv run python run_trials.py \
  --api-format openai \
  --model deepseek-flash \
  --base-url https://api.deepseek.com \
  --seeds 10 11 12 \
  --viewer
```

A window opens for each push, plays at roughly 1x real time, and closes when that push finishes. It requires a graphical desktop (X11/Wayland); on a headless machine the window is skipped silently and the trial continues as normal. Video recording is unaffected.

### Automatic video recording

Every practice or final push that reaches the simulator is recorded regardless of whether it passes or fails. If a trial ends before any push completes (for example, due to an API error, timeout, invalid action, or round limit), the script attempts to record an idle fallback video.

The per-seed `videos` list in `results/summary.json` contains the generated paths. A missing `ffmpeg` binary or recording failure prevents the trial from being reported as passed.
