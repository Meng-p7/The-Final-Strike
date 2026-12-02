# Verifier — The Final Strike

This directory owns the MuJoCo scene, hidden physical parameters, control loop, red-line checks and grading. Agents interact only through `env/curling_cli.py`.

## Layout

- `config.py` — all geometry, randomization ranges, braking and grading thresholds.
- `assets/i2rt_yam/` — locked local copy of the `mujoco_menagerie` `i2rt_yam` model and meshes.
- `scene_builder.py` — `MjSpec` scene assembly, fixed arm base, U-groove pusher, rink, red line, target and stone.
- `sim_runner.py` — align → accelerate → release/brake → free-slide loop and foul detection.
- `grade.py` — final distance, foul and pass/fail JSON.
- `api.py` — subprocess backend used by the agent console.

## Run

From the repository root:

```bash
uv sync --frozen
uv run python env/curling_cli.py init --seed 42 --session-dir /tmp/tfs-session
uv run python env/curling_cli.py observe --session-dir /tmp/tfs-session
uv run python env/curling_cli.py practice_push --force 5.0 --angle 0.0 --release-x -0.22 --session-dir /tmp/tfs-session
uv run python env/curling_cli.py final_push --force 5.3 --angle 2.6 --release-x -0.22 --session-dir /tmp/tfs-session
uv run python env/curling_cli.py grade --session-dir /tmp/tfs-session
```

## Calibration

```bash
uv run python run_calibration.py
```

The calibration runs the reference oracle and both negative controls on seeds `0, 1, 2, 3, 4`, then writes:

- `results/check-report.json` — per-seed practice/final results and aggregate acceptance;
- `results/cover.png` — offscreen MuJoCo render of a push in progress.

Expected summary:

```json
{
  "oracle_passed": 5,
  "oracle_total": 5,
  "oracle_pass_rate": 1.0,
  "blind_guess_rejected": 5,
  "redline_foul_rejected": 5,
  "negative_total": 5,
  "accepted": true
}
```

## Grading metrics

The final grade contains:

- `stone_final`: locked `(x, y)` position;
- `target`: target centre;
- `distance_error`: Euclidean distance to the target centre;
- `target_radius`: allowed radius (`0.08 m`);
- `foul`: whether any arm/pusher front edge crossed the red line;
- `passed`: `distance_error <= target_radius` and `foul == false`.

## Reset

A session is reset by re-running `init` with the same session directory, or by deleting the directory:

```bash
rm -rf /tmp/tfs-session
uv run python env/curling_cli.py init --seed 42 --session-dir /tmp/tfs-session
```

Re-initializing restores three practice pushes and one final push. Hidden parameters are reconstructed in verifier memory from the seed and are never stored in the session JSON.
