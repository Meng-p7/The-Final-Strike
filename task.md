# Agents' Physical Gaokao: The Final Strike

## Objective

Control a fixed-base `i2rt_yam` robot arm through the dedicated curling console and deliver the curling stone into the target house centred at **`(1.65, 0.0)` m**. The stone must come to rest within **0.08 m** of the target centre, and the arm or pusher must never cross the red line at **`x = 0.0` m**.

You have **3 practice pushes** and **1 final push**. Practice pushes reset the stone and arm while keeping the hidden physical parameters unchanged. The final push locks the physical state and produces the grade.

## Dedicated control console

`env/curling_cli.py` is the only permitted agent interface. It exposes the same operations as a CLI and as a small Python `Session` class. It contains no physics or grading logic.

Run all commands from the repository root with the project's isolated Python 3.12 environment:

```bash
# Start a new episode (choose any integer seed)
uv run python env/curling_cli.py init --seed 42 --session-dir /tmp/tfs-session

# Inspect target, red line, remaining practice pushes and previous landings
uv run python env/curling_cli.py observe --session-dir /tmp/tfs-session

# Practice push (at most 3)
uv run python env/curling_cli.py practice_push \
  --force 5.0 --angle 0.0 --release-x -0.22 \
  --session-dir /tmp/tfs-session

# Final push (exactly 1)
uv run python env/curling_cli.py final_push \
  --force 5.3 --angle 2.6 --release-x -0.22 \
  --session-dir /tmp/tfs-session

# Read the locked final grade
uv run python env/curling_cli.py grade --session-dir /tmp/tfs-session
```

Python equivalent:

```python
from env.curling_cli import Session

s = Session("/tmp/tfs-session", seed=42)
print(s.observe())
print(s.practice_push(force=5.0, angle=0.0, release_x=-0.22))
print(s.final_push(force=5.3, angle=2.6, release_x=-0.22))
```

## Runtime modes

The verifier uses OpenUSD assets, Isaac Lab 3.0 and the Newton/MuJoCo Warp solver. The default `paused` clock advances physics only while a push command is running. Optional `realtime` mode paces the same stepping loop to a monotonic wall clock during each push.

```bash
uv run python env/curling_cli.py init \
  --seed 42 --session-dir /tmp/tfs-session \
  --clock realtime --renderer warp_gl --device cuda:0
```

Renderer choice does not change physics or grading. `warp_gl` and `warp_camera` are lightweight closed-loop paths; `ovrtx` is an optional photo-real perception path; `none` disables frame capture.

## Push parameters

| Parameter | Allowed range | Meaning |
|---|---:|---|
| `--force` | `1.5 .. 28.0` N | Tangential push force during acceleration |
| `--angle` | `-15 .. 15` deg | Diagonal push angle around the vertical axis |
| `--release-x` | `-0.22 .. -0.02` m | World x coordinate where the pusher releases and brakes |

For every push the console performs the following sequence:

1. Retreat the shallow U-groove pusher behind the stone and align it to `-angle`.
2. Accelerate along the `+angle` diagonal with acceleration `force / stone_mass`.
3. At `release_x`, release the stone and brake the pusher with maximum servo deceleration while lifting clear.
4. Let the stone slide freely until it stops, then return its final `(x, y)` and foul status.

## Red-line restrictions

- The red line is at **`x = 0.0` m**.
- If any part of the arm or the pusher head reaches or crosses `x >= 0.0` at any time, the push is a foul.
- A foul can never pass, even if the stone finishes inside the target radius.
- Pushes outside the allowed parameter ranges, a fourth practice push, or a second final push are rejected by the console.

## Hidden physics

Each seed hides:

- ice kinetic friction coefficient in `[0.08, 0.22]`;
- stone mass in `[0.35, 0.85] kg`;
- lateral ice tilt in `[-2.1, -0.7] deg` or `[0.7, 2.1] deg`.

These parameters are reconstructed only inside the verifier process and are not returned by `observe` or written to the session state.

## Passing standard

A run passes only when all of the following hold:

```text
final stone distance to (1.65, 0.0) <= 0.08 m
no arm/pusher red-line foul
exactly one final push used
```
