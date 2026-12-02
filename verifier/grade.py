"""Grading for the-final-strike. Reads the locked final physical state."""
from __future__ import annotations

import math

from .config import Config


def grade(final_x: float, final_y: float, foul: bool, cfg: Config) -> dict:
    g = cfg.geometry
    dist = math.hypot(final_x - g.target_xy[0], final_y - g.target_xy[1])
    passed = (not foul) and dist <= g.target_radius
    return {
        "stone_final": [round(final_x, 4), round(final_y, 4)],
        "target": list(g.target_xy),
        "distance_error": round(dist, 4),
        "target_radius": g.target_radius,
        "foul": bool(foul),
        "passed": bool(passed),
    }
