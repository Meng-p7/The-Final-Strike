# Verifier — The Final Strike v2

This directory owns the OpenUSD scene launch, hidden physical parameters, Newton/MJWarp control loop, red-line checks, rendering adapters and grading. Agents interact only through `env/curling_cli.py`.

## Layout

- `config.py` — geometry, randomization, push rules, solver settings and locked versions.
- `backend.py` — kit-less Isaac Lab 3.0 launch, `NewtonCfg(MJWarpSolverCfg(...))`, native Newton state/control access and renderer capture.
- `controller.py` — damped-least-squares IK and align → push → release/brake → slide state machine.
- `render.py` — renderer-independent RGB capture and MP4 encoding.
- `grade.py` — final distance, foul and pass/fail JSON.
- `api.py` — subprocess backend used by the public console.
- `probes.py` — CPU/CUDA physics regression probes.

Canonical assets are under `assets/usd/the_final_strike`. Source MJCF/STL inputs are under `assets/source`. Legacy standalone MuJoCo code is isolated under `sim-audit/mujoco`.

## Run

From the repository root on a supported Ubuntu/CUDA machine:

```bash
uv sync --frozen
uv run python env/curling_cli.py init --seed 42 --session-dir /tmp/tfs-session --device cuda:0
uv run python env/curling_cli.py observe --session-dir /tmp/tfs-session
uv run python env/curling_cli.py practice_push --force 5.0 --angle 0.0 --release-x -0.22 --session-dir /tmp/tfs-session
uv run python env/curling_cli.py final_push --force 5.3 --angle 2.6 --release-x -0.22 --session-dir /tmp/tfs-session
uv run python env/curling_cli.py grade --session-dir /tmp/tfs-session
```

`--clock paused` is deterministic and default. `--clock realtime` paces physics to wall time during each push. `--renderer` accepts `none`, `warp_gl`, `warp_camera` or `ovrtx`.

## Calibration

```bash
uv run python run_calibration.py --device cuda:0
```

The calibration runs the reference oracle and both negative controls on seeds `0, 1, 2, 3, 4`, then writes:

- `results/check-report.json` — per-seed practice/final results and aggregate acceptance;
- `results/cover.png` — a frame rendered through the v2 renderer.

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

## Physics probes

```bash
uv run python -m verifier.probes --device cpu
uv run python -m verifier.probes --device cuda:0
```

The probes validate USD import, finite state, Coulomb free-slide distance and repeatability. They use Newton directly and do not launch Isaac Lab.

## Grading metrics

The final grade contains:

- `stone_final`: locked `(x, y)` position;
- `target`: target centre;
- `distance_error`: Euclidean distance to the target centre;
- `target_radius`: allowed radius (`0.08 m`);
- `foul`: whether any arm/pusher front edge crossed the red line;
- `passed`: `distance_error <= target_radius` and `foul == false`.

## Reset

A session is reset by re-running `init` with the same session directory. Hidden parameters are reconstructed in verifier memory from the seed and are never stored in the session JSON.
