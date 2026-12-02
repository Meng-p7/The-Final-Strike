"""Subprocess backend bridging env/curling_cli.py and the verifier.

Each invocation rebuilds the physical session from `<session-dir>/state.json`
(which only the verifier reads/writes), executes one command, and prints a
single JSON object on stdout. Hidden parameters never leave this module.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import CONFIG
from .grade import grade as grade_fn
from .scene_builder import build_model
from .sim_runner import run_push
from .video import PushVideoRecorder, record_idle_video

STATE_FILE = "state.json"
DEFAULT_SESSION_DIR = Path(tempfile.gettempdir()) / f"the-final-strike-{os.getuid()}"

# Verifier-only fields and file names must never appear in agent-facing JSON.
_SENSITIVE_KEYS = frozenset({"seed", "friction_mu", "stone_mass", "tilt_deg"})


class Rejected(Exception):
    """A command refused before any physics is simulated."""


def _public(value: Any) -> Any:
    """Return a copy of `value` with verifier-only details removed."""
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if k not in _SENSITIVE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_public(v) for v in value]
    if isinstance(value, str):
        return value.replace(STATE_FILE, "<session-state>")
    return value


def _state_path(session_dir: str) -> Path:
    return Path(session_dir) / STATE_FILE


def _load(session_dir: str) -> dict:
    p = _state_path(session_dir)
    if not p.exists():
        raise Rejected("session not initialised; run init first")
    return json.loads(p.read_text())


def _save(session_dir: str, state: dict) -> None:
    Path(session_dir).mkdir(parents=True, exist_ok=True)
    _state_path(session_dir).write_text(json.dumps(state, indent=2))


def _sample_hidden(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    r = CONFIG.randomization
    mu = float(rng.uniform(*r.friction_mu))
    mass = float(rng.uniform(*r.stone_mass))
    mag = float(rng.uniform(*r.tilt_deg_mag))
    sign = float(rng.choice([-1.0, 1.0]))
    return {"friction_mu": mu, "stone_mass": mass, "tilt_deg": sign * mag}


def _validate_push(force: float, angle: float, release_x: float) -> None:
    r = CONFIG.rules
    if not (r.force_range[0] <= force <= r.force_range[1]):
        raise Rejected(f"force {force} outside [{r.force_range[0]}, {r.force_range[1]}]")
    if not (r.angle_range[0] <= angle <= r.angle_range[1]):
        raise Rejected(f"angle {angle} outside [{r.angle_range[0]}, {r.angle_range[1]}]")
    if not (r.release_x_range[0] <= release_x <= r.release_x_range[1]):
        raise Rejected(f"release_x {release_x} outside [{r.release_x_range[0]}, {r.release_x_range[1]}]")


def _make_viewer(model, data):
    """Open a passive MuJoCo viewer, or return None when no display is available."""
    if os.environ.get("TFS_VIEWER") != "1":
        return None
    try:
        import mujoco.viewer
        return mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    except Exception:
        # Headless machines (CI, SSH without forwarding) simply skip the window.
        return None


def _do_push(state: dict, force: float, angle: float, release_x: float) -> dict:
    # Hidden parameters are deterministically reconstructed in memory from the
    # public seed; they are never written to the session state on disk.
    h = _sample_hidden(state["seed"])
    model, data, ids = build_model(CONFIG, h["friction_mu"], h["stone_mass"])
    video_path = os.environ.get("TFS_VIDEO_PATH")
    recorder = PushVideoRecorder(model, video_path) if video_path else None
    viewer = _make_viewer(model, data)
    viewer_tick = 0

    def frame_hook(_data, t):
        if recorder is not None:
            recorder(_data, t)
        nonlocal viewer_tick
        if viewer is not None and viewer.is_running():
            viewer_tick += 1
            if viewer_tick % 10 == 0:
                viewer.sync()
                # Simulated time advances 0.001 s/step; slow the window to ~1x real time.
                time.sleep(0.01)

    try:
        res = run_push(model, data, ids, CONFIG, force, angle, release_x,
                       tilt_deg=h["tilt_deg"], frame_hook=frame_hook)
    finally:
        if recorder is not None:
            recorder.close()
        if viewer is not None:
            viewer.close()
    return res


def cmd_init(args) -> dict:
    state = {
        "task_id": "the-final-strike",
        "seed": args.seed,
        "practice_left": CONFIG.rules.max_practice,
        "practice_history": [],
        "final": None,
        "grade": None,
    }
    _save(args.session_dir, state)
    return {"ok": True, "practice_left": state["practice_left"]}


def cmd_observe(args) -> dict:
    st = _load(args.session_dir)
    g = CONFIG.geometry
    return {
        "target_xy": list(g.target_xy),
        "target_radius": g.target_radius,
        "redline_x": g.redline_x,
        "stone_start_xy": list(g.stone_start_xy),
        "practice_left": st["practice_left"],
        "practice_history": [
            {k: e[k] for k in ("force", "angle_deg", "release_x", "x", "y", "foul")}
            for e in st["practice_history"]
        ],
        "final_done": st["final"] is not None,
    }


def _push_common(args, is_final: bool) -> dict:
    st = _load(args.session_dir)
    _validate_push(args.force, args.angle, args.release_x)
    if is_final:
        if st["final"] is not None:
            raise Rejected("final_push already used")
        if CONFIG.rules.max_final < 1:
            raise Rejected("no final push allowed")
    else:
        if st["final"] is not None:
            raise Rejected("episode already finished; no practice pushes after final_push")
        if st["practice_left"] <= 0:
            raise Rejected("no practice pushes left")
    res = _do_push(st, args.force, args.angle, args.release_x)
    entry = {k: res[k] for k in ("force", "angle_deg", "release_x", "x", "y", "foul")}
    if is_final:
        st["final"] = entry
        st["grade"] = grade_fn(res["x"], res["y"], res["foul"], CONFIG)
        out = dict(entry)
        out["grade"] = st["grade"]
    else:
        st["practice_left"] -= 1
        st["practice_history"].append(entry)
        out = dict(entry)
        out["practice_left"] = st["practice_left"]
    _save(args.session_dir, st)
    return out


def cmd_grade(args) -> dict:
    st = _load(args.session_dir)
    if st["grade"] is None:
        raise Rejected("no final push recorded yet")
    return st["grade"]


def cmd_record_idle(args) -> dict:
    h = _sample_hidden(args.seed)
    model, _, _ = build_model(CONFIG, h["friction_mu"], h["stone_mass"])
    record_idle_video(model, args.output, duration=2.0)
    return {"ok": True, "video": args.output}


def main() -> None:
    ap = argparse.ArgumentParser(prog="verifier.api")
    ap.add_argument("command", choices=["init", "observe", "practice_push", "final_push", "grade", "record_idle"])
    ap.add_argument("--session-dir", default=str(DEFAULT_SESSION_DIR))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", type=float, default=0.0)
    ap.add_argument("--angle", type=float, default=0.0)
    ap.add_argument("--release-x", type=float, default=-0.1)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    try:
        if args.command == "init":
            out = cmd_init(args)
        elif args.command == "observe":
            out = cmd_observe(args)
        elif args.command == "practice_push":
            out = _push_common(args, is_final=False)
        elif args.command == "final_push":
            out = _push_common(args, is_final=True)
        elif args.command == "record_idle":
            if not args.output:
                raise Rejected("record_idle requires --output")
            out = cmd_record_idle(args)
        else:
            out = cmd_grade(args)
    except Rejected as exc:
        # Rejections are returned as JSON too, and never reach the simulator.
        out = {"ok": False, "error": str(exc)}
    json.dump(_public(out), sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
