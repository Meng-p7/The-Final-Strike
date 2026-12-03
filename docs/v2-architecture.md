# The Final Strike v2 architecture

## Migration baseline

The v2 branch targets the first mutually compatible GA stack verified from the
upstream release manifests:

| Component | Locked version | Reason |
| --- | --- | --- |
| Isaac Lab | `3.0.0` | GA release with kit-less Newton launch |
| Newton | `1.6.1` | Version pinned by Isaac Lab 3.0.0 |
| Warp | `1.17.0` | Version pinned by Isaac Lab 3.0.0 |
| MuJoCo Warp | `3.12.0` | Compatible release required by Newton 1.6.1 |
| MuJoCo USD converter | `0.6.0` | Converts MJCF 3.12 assets without upgrading the solver stack |
| Python | `3.12` | Isaac Lab 3.0 supported runtime |

Newer releases are deliberately not mixed into this branch. In particular,
Newton 1.8 and MuJoCo Warp 4.1 are not drop-in upgrades for the Isaac Lab 3.0.0
manifest.

## Layers

1. **Public console** — `env/curling_cli.py` remains the only agent-facing API.
   It forwards JSON commands to the verifier and never imports physics code.
2. **Verifier orchestration** — `verifier/api.py` owns session state, hidden
   parameter reconstruction, validation, grading and backend selection.
3. **Scene and assets** — canonical runtime assets are OpenUSD. MJCF/STL files
   under `assets/source/` are retained only as reproducible import inputs.
4. **Physics** — `verifier/backend.py` launches Isaac Lab 3.0 through
   `launch_simulation`, selects `NewtonCfg(MJWarpSolverCfg(...))`, and exposes a
   small backend-neutral interface to the task controller.
5. **Task controller** — `verifier/controller.py` implements the
   align → push → release/brake → slide state machine and red-line latch. The
   short contact/push phase uses a kinematic contact constraint for deterministic
   release; the free-slide phase is fully simulated by Newton/MJWarp with hidden
   friction, mass and lateral tilt.
6. **Rendering** — `verifier/render.py` separates the lightweight Warp/OpenGL
   closed-loop path from optional OVRTX or mesh+3DGS perception rendering.
7. **Audit** — standalone MuJoCo code and legacy assets used for cross-simulator
   comparison live under `sim-audit/` and are never imported by the main runtime.

## Clock modes

- `paused` (default): physics advances only when the verifier executes a push.
  This preserves the original benchmark semantics and deterministic calibration.
- `realtime`: a persistent worker advances the same Newton scene against a
  monotonic wall clock while the agent decides. The worker exposes the same
  public observations and locks the final grade after the final push.

Both modes use the same USD scene, solver configuration, controller and grader.

## Scene contract

The canonical USD component contains:

- `/the_final_strike/Geometry/arm`: fixed-base `i2rt_yam` articulation with the U-groove pusher;
- `/the_final_strike/Geometry/ice`, walls, red line, target house and pedestal;
- `/the_final_strike/Geometry/stone`: free rigid body with authored mass and friction;
- `/PhysicsScene`: source physics-scene metadata. Isaac Lab authors the active `/physicsScene` and selects Newton/MJWarp through `MJWarpSolverCfg`.

At runtime the component is referenced under `/World/Scene`; label-suffix selection keeps the backend independent of that composition prefix.

Hidden friction, stone mass and lateral tilt are applied only inside the
verifier before stepping. They are never included in agent-facing observations
or session JSON.

## Rendering contract

- **Tier 1**: Newton Warp renderer or Newton GL visualizer for RL, closed-loop
  control and calibration video.
- **Tier 2**: OVRTX through OpenUSD for photo-real perception. A mesh+3DGS
  adapter can consume the same USD transforms without changing physics.
- Renderer choice is independent of `physics=newton_mjwarp`; no Kit process is
  started for the default path.

## Validation strategy

Local Windows validation covers syntax, import boundaries, USD structure,
configuration, grading, session isolation and deterministic hidden sampling.
Ubuntu 22.04 validation covers CPU/device launch and headless MJWarp stepping.
Cloud CUDA validation covers GPU determinism, contact probes, rendering and
calibration. Unsupported checks are reported as skipped rather than passed.
