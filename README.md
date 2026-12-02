# The Final Strike

An isolated MuJoCo benchmark for physical reasoning: agents use 3 probe pushes behind a boundary to infer hidden friction before one final curling-stone strike.

> This task is a contributed benchmark problem for `http://agentfrontierlab.org/agents-physical-gaokao/`, and will be merged into the official repository upon review approval.

![cover.png](cover.png)

## Task

A fixed-base `i2rt_yam` arm uses a shallow U-groove pusher to perform a Push-and-Release strike. The agent gets **3 practice pushes** and **1 final push**. Hidden ice friction, stone mass, and lateral slope must be inferred from probe results before the final shot.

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

`run_trials.py` uses only the Python standard library and supports OpenAI-compatible Chat Completions APIs, including DeepSeek.

```bash
export DEEPSEEK_API_KEY="..."
uv run python run_trials.py --model deepseek-chat --seeds 10 11 12

# OpenAI-compatible endpoint
export OPENAI_API_KEY="..."
uv run python run_trials.py \
  --model gpt-4o-mini \
  --base-url https://api.openai.com/v1 \
  --seeds 10 11 12
```

Trial traces, token usage, and recorded video paths are appended to `results/summary.json` without overwriting other models' records.

### Use your own OpenAI-compatible API

```bash
export MY_API_KEY="..."
uv run python run_trials.py \
  --model your-model-name \
  --base-url https://your-api.example.com/v1 \
  --api-key "$MY_API_KEY" \
  --seeds 10 11 12 \
  --video-dir results/videos
```

The endpoint must expose `POST /chat/completions` and accept Bearer authentication. If `--api-key` is omitted, the script reads `DEEPSEEK_API_KEY` first, then `OPENAI_API_KEY`.

### Automatic video recording

Every practice or final push that reaches the simulator is recorded regardless of whether it passes or fails. If a trial ends before any push completes (API error, timeout, invalid actions, or round limit), an initial-scene diagnostic video is generated automatically:

```text
results/videos/<model>_seed<seed>_practice1.mp4
results/videos/<model>_seed<seed>_practice2.mp4
results/videos/<model>_seed<seed>_practice3.mp4
results/videos/<model>_seed<seed>_final.mp4
results/videos/<model>_seed<seed>_no_push.mp4
```

The per-seed `videos` list in `results/summary.json` contains the generated paths. A missing `ffmpeg` binary or recording failure prevents the trial from being reported as passed.
