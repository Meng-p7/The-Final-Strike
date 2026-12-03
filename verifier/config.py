"""Central configuration for The Final Strike v2 verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENE_USD = ROOT / "assets" / "usd" / "the_final_strike" / "the_final_strike.usda"


@dataclass(frozen=True)
class Geometry:
    arm_base_xy: tuple[float, float] = (-0.72, 0.0)
    arm_base_z: float = 0.10
    stone_start_xy: tuple[float, float] = (-0.36, 0.0)
    stone_radius: float = 0.055
    stone_height: float = 0.045
    redline_x: float = 0.0
    target_xy: tuple[float, float] = (1.65, 0.0)
    target_radius: float = 0.08
    rink_x: tuple[float, float] = (-1.05, 2.35)
    rink_y: tuple[float, float] = (-0.65, 0.65)
    wall_height: float = 0.06


@dataclass(frozen=True)
class Randomization:
    friction_mu: tuple[float, float] = (0.08, 0.22)
    stone_mass: tuple[float, float] = (0.35, 0.85)
    tilt_deg_mag: tuple[float, float] = (0.7, 2.1)
    gravity: float = 9.81


@dataclass(frozen=True)
class PushRules:
    max_practice: int = 3
    max_final: int = 1
    force_range: tuple[float, float] = (1.5, 28.0)
    angle_range: tuple[float, float] = (-15.0, 15.0)
    release_x_range: tuple[float, float] = (-0.22, -0.02)
    runup_gap: float = 0.08
    brake_decel: float = 55.0
    align_time: float = 1.2
    ready_xy: tuple[float, float] = (-0.55, 0.0)
    tip_z: float = 0.024
    slide_timeout: float = 14.0
    rest_speed: float = 2e-3
    rest_hold: float = 0.4


@dataclass(frozen=True)
class Sim:
    timestep: float = 0.001
    render_dt: float = 1.0 / 30.0
    ik_lambda: float = 1e-3
    ik_iters: int = 60
    ik_iters_track: int = 8
    ik_tol: float = 2e-4
    solver_iterations: int = 100
    solver_ls_iterations: int = 50
    njmax: int = 4096
    nconmax: int = 2048


@dataclass(frozen=True)
class Runtime:
    clock: str = "paused"
    renderer: str = "warp_gl"
    device: str = "cuda:0"
    realtime_timeout: float = 30.0


@dataclass(frozen=True)
class Versions:
    isaaclab: str = "3.0.0"
    newton: str = "1.6.1"
    warp: str = "1.17.0"
    mujoco_warp: str = "3.12.0"
    mujoco_usd_converter: str = "0.6.0"


@dataclass(frozen=True)
class Config:
    geometry: Geometry = field(default_factory=Geometry)
    randomization: Randomization = field(default_factory=Randomization)
    rules: PushRules = field(default_factory=PushRules)
    sim: Sim = field(default_factory=Sim)
    runtime: Runtime = field(default_factory=Runtime)
    versions: Versions = field(default_factory=Versions)


CONFIG = Config()
