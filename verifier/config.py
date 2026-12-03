"""Central configuration for the-final-strike task.

All geometry, randomization ranges, braking parameters and grading
thresholds live here so the task can be re-tuned from a single file.
This module is part of the *verifier* — agents never import it.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Geometry:
    # world x/y layout (metres), table surface is z = 0
    arm_base_xy: tuple[float, float] = (-0.72, 0.0)
    arm_base_z: float = 0.10            # pedestal riser height
    stone_start_xy: tuple[float, float] = (-0.36, 0.0)
    stone_radius: float = 0.055
    stone_height: float = 0.045
    redline_x: float = 0.0              # hog line: any arm geom x >= this fouls
    target_xy: tuple[float, float] = (1.65, 0.0)
    target_radius: float = 0.08         # pass radius around the button
    # ice rink extent (visual + collision plane covers everything)
    rink_x: tuple[float, float] = (-1.05, 2.35)
    rink_y: tuple[float, float] = (-0.65, 0.65)
    wall_height: float = 0.06


@dataclass(frozen=True)
class Randomization:
    """Hidden physical parameters, sampled per episode from `seed`."""
    friction_mu: tuple[float, float] = (0.08, 0.22)      # ice kinetic friction
    stone_mass: tuple[float, float] = (0.35, 0.85)       # kg
    tilt_deg_mag: tuple[float, float] = (0.7, 2.1)       # |lateral tilt| in degrees
    gravity: float = 9.81


@dataclass(frozen=True)
class PushRules:
    max_practice: int = 3
    max_final: int = 1
    force_range: tuple[float, float] = (1.5, 28.0)       # N
    angle_range: tuple[float, float] = (-15.0, 15.0)     # deg
    release_x_range: tuple[float, float] = (-0.22, -0.02)
    runup_gap: float = 0.08              # pusher start gap behind the stone
    brake_decel: float = 55.0            # m/s^2 max servo braking deceleration
    align_time: float = 1.2              # s, move pusher to push-start pose
    ready_xy: tuple[float, float] = (-0.55, 0.0)         # parked tip position
    tip_z: float = 0.024                 # pusher tip working height
    slide_timeout: float = 14.0          # s, max free-slide simulation
    rest_speed: float = 2e-3             # m/s, stone considered at rest
    rest_hold: float = 0.4               # s, must stay below rest_speed


@dataclass(frozen=True)
class Sim:
    timestep: float = 0.001
    ik_lambda: float = 1e-3
    ik_iters: int = 60
    ik_iters_track: int = 8
    ik_tol: float = 2e-4


@dataclass(frozen=True)
class Config:
    geometry: Geometry = field(default_factory=Geometry)
    randomization: Randomization = field(default_factory=Randomization)
    rules: PushRules = field(default_factory=PushRules)
    sim: Sim = field(default_factory=Sim)


CONFIG = Config()
