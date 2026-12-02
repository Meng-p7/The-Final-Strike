"""Reference agent for the-final-strike.

The oracle deliberately uses ONLY the public agent interface in
``env/curling_cli.py``. It never imports verifier code or reads session state.

Calibration strategy (three practice pushes):
  1. low force, zero angle -> estimate longitudinal response
  2. estimated target force, zero angle -> refine x(force), measure drift
  3. refined target force, opposite-to-drift angle -> measure angle response

A local linear response surface x(F, a), y(F, a) is then solved for the
single final push.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.curling_cli import Session

TARGET_X = 1.65
TARGET_Y = 0.0
RELEASE_X = -0.22
F_LOW = 1.5
A_PROBE = 10.0


def _push(session: Session, force: float, angle: float) -> dict:
    return session.practice_push(force=force, angle=angle, release_x=RELEASE_X)


def _linear_x(points: list[dict]) -> tuple[float, float]:
    """Return intercept, slope of x = intercept + slope * force."""
    p1, p2 = points
    slope = (p2["x"] - p1["x"]) / (p2["force"] - p1["force"])
    return p1["x"] - slope * p1["force"], slope


def _solve_surface(p1: dict, p2: dict, p3: dict) -> tuple[float, float]:
    # x = bx + bf*F + ba*a ; y = by + bf2*F + ba2*a
    bx, bf = _linear_x([p1, p2])
    by = p1["y"]
    cf = (p2["y"] - p1["y"]) / (p2["force"] - p1["force"])
    a3 = p3["angle_deg"]
    ba = (p3["x"] - (bx + bf * p3["force"])) / a3
    ca = (p3["y"] - (by + cf * p3["force"])) / a3

    det = bf * ca - ba * cf
    if abs(det) < 1e-9:
        raise RuntimeError("degenerate calibration response surface")
    force = ((TARGET_X - bx) * ca - ba * (-by)) / det
    angle = (bf * (-by) - (TARGET_X - bx) * cf) / det
    return force, angle


def solve(seed: int, session_dir: str | None = None, verbose: bool = True) -> dict:
    own_tmp = session_dir is None
    if session_dir is None:
        session_dir = tempfile.mkdtemp(prefix=f"tfs-oracle-{seed}-")
    session = Session(session_dir, seed=seed)
    obs = session.observe()
    target_x, target_y = obs["target_xy"]

    # 1) low-force probe
    p1 = _push(session, F_LOW, 0.0)
    # Use the public release coordinate as a conservative intercept estimate.
    k = max((p1["x"] - RELEASE_X) / F_LOW, 1e-6)
    f_guess = max(F_LOW + 0.05, min(27.5, (target_x - RELEASE_X) / k))

    # 2) zero-angle target-force probe
    p2 = _push(session, f_guess, 0.0)
    bx, bf = _linear_x([p1, p2])
    f_target = max(F_LOW, min(27.5, (target_x - bx) / bf))
    y_zero = p1["y"] + (p2["y"] - p1["y"]) * (f_target - p1["force"]) / (p2["force"] - p1["force"])

    # 3) angle probe opposite to the observed drift
    a_probe = -A_PROBE if y_zero >= 0.0 else A_PROBE
    p3 = _push(session, f_target, a_probe)
    force, angle = _solve_surface(p1, p2, p3)
    force = max(1.5, min(28.0, force))
    angle = max(-15.0, min(15.0, angle))
    # Keep x on target after clamping the angle.
    bx, bf = _linear_x([p1, p2])
    a3 = p3["angle_deg"]
    ba = (p3["x"] - (bx + bf * p3["force"])) / a3
    force = max(1.5, min(28.0, (target_x - bx - ba * angle) / bf))

    final = session.final_push(force=force, angle=angle, release_x=RELEASE_X)
    grade = final["grade"]
    report = {
        "seed": seed,
        "practice": [p1, p2, p3],
        "planned_final": {"force": round(force, 6), "angle_deg": round(angle, 6),
                          "release_x": RELEASE_X},
        "final": final,
        "passed": grade["passed"],
    }
    if verbose:
        print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(prog="oracle.solve")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session-dir", default=None)
    args = ap.parse_args()
    report = solve(args.seed, args.session_dir)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
