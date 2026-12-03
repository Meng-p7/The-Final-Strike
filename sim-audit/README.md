# Simulation audit

This directory contains legacy standalone MuJoCo code used only for external benchmarking and optional cross-simulator validation. It is not imported by the v2 runtime.

- `mujoco/scene_builder.py` — legacy MjSpec scene assembly.
- `mujoco/sim_runner.py` — legacy MuJoCo push loop.
- `mujoco/video.py` — legacy MuJoCo offscreen recorder.
- `mujoco/config.py` — legacy task constants.

The canonical v2 scene is the OpenUSD component under `assets/usd/the_final_strike`; the main solver is Newton/MuJoCo Warp through Isaac Lab 3.0.
