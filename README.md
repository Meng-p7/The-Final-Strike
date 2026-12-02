# The Final Strike

An isolated MuJoCo benchmark for physical reasoning: agents use 3 probe pushes behind a boundary to infer hidden friction before one final curling-stone strike.

> This task is a contributed benchmark problem for `http://agentfrontierlab.org/agents-physical-gaokao/`, and will be merged into the official repository upon review approval.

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

This runs the oracle and both negative controls across five seeds, then writes `results/check-report.json` and `results/cover.png`.

## Model trials

`run_trials.py` uses only the Python standard library and supports OpenAI-compatible Chat Completions APIs (including DeepSeek) and Claude through Anthropic's native Messages API.

### OpenAI-compatible API

```bash
export MY_API_KEY="..."
uv run python run_trials.py \
  --api-format openai \
  --model your-model-name \
  --base-url https://your-api.example.com/v1 \
  --api-key "$MY_API_KEY" \
  --seeds 10 11 12 \
  --video-dir results/videos
```

The endpoint must expose `POST /chat/completions` and accept Bearer authentication. If `--api-key` is omitted, the script reads `DEEPSEEK_API_KEY` first, then `OPENAI_API_KEY`. The default base URL is `https://api.deepseek.com/v1`.

### Claude native Anthropic API

```bash
export ANTHROPIC_API_KEY="..."
uv run python run_trials.py \
  --api-format anthropic \
  --model claude-sonnet-4-5 \
  --base-url https://api.anthropic.com/v1 \
  --api-key "$ANTHROPIC_API_KEY" \
  --seeds 10 11 12 \
  --video-dir results/videos
```

This mode calls Anthropic's native `POST /messages` endpoint, uses `x-api-key` and `anthropic-version` headers, and formats tools and tool results using Anthropic's native Messages API schema. `--base-url` defaults to `https://api.anthropic.com/v1`; if `--api-key` is omitted, the script reads `ANTHROPIC_API_KEY` first (then `OPENAI_API_KEY`).

### Automatic video recording

Every practice or final push that reaches the simulator is recorded regardless of whether it passes or fails. If a trial ends before any push completes (for example, due to an API error, timeout, invalid action, or round limit), the script attempts to record an idle fallback video.

The per-seed `videos` list in `results/summary.json` contains the generated paths. A missing `ffmpeg` binary or recording failure prevents the trial from being reported as passed.
