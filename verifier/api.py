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
from pathlib import Path

import numpy as np

from .config import CONFIG
from .grade import grade as grade_fn
from .scene_builder import build_model
from .sim_runner import run_push
from .video import PushVideoRecorder, record_idle_video

STATE_FILE = "state.json"
DEFAULT_SESSION_DIR = Path(tempfile.gettempdir()) / f"the-final-strike-{os.getuid()}"


def _state_path(session_dir: str) -> Path:
    return Path(session_dir) / STATE_FILE


def _load(session_dir: str) -> dict:
    p = _state_path(session_dir)
    if not p.exists():
        raise SystemExit(f"session not initialised: {p} (run `init --seed N` first)")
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
        raise SystemExit(f"force {force} outside {r.force_range}")
    if not (r.angle_range[0] <= angle <= r.angle_range[1]):
        raise SystemExit(f"angle {angle} outside {r.angle_range}")
    if not (r.release_x_range[0] <= release_x <= r.release_x_range[1]):
        raise SystemExit(f"release_x {release_x} outside {r.release_x_range}")


def _do_push(state: dict, force: float, angle: float, release_x: float) -> dict:
    # Hidden parameters are deterministically reconstructed in memory from the
    # public seed; they are never written to the session state on disk.
    h = _sample_hidden(state["seed"])
    model, data, ids = build_model(CONFIG, h["friction_mu"], h["stone_mass"])
    video_path = os.environ.get("TFS_VIDEO_PATH")
    recorder = PushVideoRecorder(model, video_path) if video_path else None
    try:
        res = run_push(model, data, ids, CONFIG, force, angle, release_x,
                       tilt_deg=h["tilt_deg"], frame_hook=recorder)
    finally:
        if recorder is not None:
            recorder.close()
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
    return {"ok": True, "seed": args.seed, "practice_left": state["practice_left"]}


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
            raise SystemExit("final_push already used")
        if CONFIG.rules.max_final < 1:
            raise SystemExit("no final push allowed")
    else:
        if st["practice_left"] <= 0:
            raise SystemExit("no practice pushes left")
        if st["final"] is not None:
            raise SystemExit("episode already finished")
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
        raise SystemExit("no final push recorded yet")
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
            raise SystemExit("record_idle requires --output")
        out = cmd_record_idle(args)
    else:
        out = cmd_grade(args)
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
