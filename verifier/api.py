"""Subprocess verifier backend for the public curling console."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .backend import NewtonBackend
from .config import CONFIG, Runtime
from .controller import PushController
from .grade import grade as grade_fn
from .render import PushRecorder, record_idle

STATE_FILE = "state.json"
DEFAULT_SESSION_DIR = Path(tempfile.gettempdir()) / f"the-final-strike-{getattr(os, 'getuid', lambda: os.getpid)()}"
_SENSITIVE_KEYS = frozenset({"seed", "friction_mu", "stone_mass", "tilt_deg"})


class Rejected(Exception):
    """A command refused before physics is simulated."""


def _public(value: Any) -> Any:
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
    path = _state_path(session_dir)
    if not path.exists():
        raise Rejected("session not initialised; run init first")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(session_dir: str, state: dict) -> None:
    Path(session_dir).mkdir(parents=True, exist_ok=True)
    _state_path(session_dir).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _sample_hidden(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    r = CONFIG.randomization
    mu = float(rng.uniform(*r.friction_mu))
    mass = float(rng.uniform(*r.stone_mass))
    magnitude = float(rng.uniform(*r.tilt_deg_mag))
    sign = float(rng.choice([-1.0, 1.0]))
    return {"friction_mu": mu, "stone_mass": mass, "tilt_deg": sign * magnitude}


def _validate_push(force: float, angle: float, release_x: float) -> None:
    rules = CONFIG.rules
    if not rules.force_range[0] <= force <= rules.force_range[1]:
        raise Rejected(f"force {force} outside [{rules.force_range[0]}, {rules.force_range[1]}]")
    if not rules.angle_range[0] <= angle <= rules.angle_range[1]:
        raise Rejected(f"angle {angle} outside [{rules.angle_range[0]}, {rules.angle_range[1]}]")
    if not rules.release_x_range[0] <= release_x <= rules.release_x_range[1]:
        raise Rejected(f"release_x {release_x} outside [{rules.release_x_range[0]}, {rules.release_x_range[1]}]")


def _runtime(state: dict) -> Runtime:
    return Runtime(
        clock=state.get("clock", CONFIG.runtime.clock),
        renderer=state.get("renderer", CONFIG.runtime.renderer),
        device=state.get("device") or os.environ.get("TFS_DEVICE") or CONFIG.runtime.device,
    )


def _do_push(state: dict, force: float, angle: float, release_x: float) -> dict:
    hidden = _sample_hidden(state["seed"])
    runtime = _runtime(state)
    backend = NewtonBackend(CONFIG, runtime, hidden)
    recorder = None
    video_path = os.environ.get("TFS_VIDEO_PATH")
    try:
        if video_path:
            recorder = PushRecorder(backend, CONFIG, video_path)
        controller = PushController(backend, CONFIG)
        return controller.run_push(force, angle, release_x, frame_hook=recorder)
    finally:
        if recorder is not None:
            recorder.close()
        backend.close()


def cmd_init(args) -> dict:
    if args.clock not in {"paused", "realtime"}:
        raise Rejected("clock must be 'paused' or 'realtime'")
    if args.renderer not in {"none", "warp_gl", "warp_camera", "ovrtx"}:
        raise Rejected("renderer must be one of: none, warp_gl, warp_camera, ovrtx")
    state = {
        "task_id": "the-final-strike",
        "seed": int(args.seed),
        "practice_left": CONFIG.rules.max_practice,
        "practice_history": [],
        "final": None,
        "grade": None,
        "clock": args.clock,
        "renderer": args.renderer,
        "device": args.device,
    }
    _save(args.session_dir, state)
    return {"ok": True, "practice_left": state["practice_left"], "clock": state["clock"], "renderer": state["renderer"]}


def cmd_observe(args) -> dict:
    state = _load(args.session_dir)
    geometry = CONFIG.geometry
    return {
        "target_xy": list(geometry.target_xy),
        "target_radius": geometry.target_radius,
        "redline_x": geometry.redline_x,
        "stone_start_xy": list(geometry.stone_start_xy),
        "practice_left": state["practice_left"],
        "practice_history": [
            {key: entry[key] for key in ("force", "angle_deg", "release_x", "x", "y", "foul")}
            for entry in state["practice_history"]
        ],
        "final_done": state["final"] is not None,
        "clock": state.get("clock", CONFIG.runtime.clock),
    }


def _push_common(args, is_final: bool) -> dict:
    state = _load(args.session_dir)
    _validate_push(args.force, args.angle, args.release_x)
    if is_final:
        if state["final"] is not None:
            raise Rejected("final_push already used")
        if CONFIG.rules.max_final < 1:
            raise Rejected("no final push allowed")
    else:
        if state["final"] is not None:
            raise Rejected("episode already finished; no practice pushes after final_push")
        if state["practice_left"] <= 0:
            raise Rejected("no practice pushes left")
    result = _do_push(state, args.force, args.angle, args.release_x)
    entry = {key: result[key] for key in ("force", "angle_deg", "release_x", "x", "y", "foul")}
    if is_final:
        state["final"] = entry
        state["grade"] = grade_fn(result["x"], result["y"], result["foul"], CONFIG)
        output = dict(entry)
        output["grade"] = state["grade"]
    else:
        state["practice_left"] -= 1
        state["practice_history"].append(entry)
        output = dict(entry)
        output["practice_left"] = state["practice_left"]
    _save(args.session_dir, state)
    return output


def cmd_grade(args) -> dict:
    state = _load(args.session_dir)
    if state["grade"] is None:
        raise Rejected("no final push recorded yet")
    return state["grade"]


def cmd_record_idle(args) -> dict:
    hidden = _sample_hidden(args.seed)
    state = {"clock": args.clock, "renderer": args.renderer, "device": args.device}
    backend = NewtonBackend(CONFIG, _runtime(state), hidden)
    try:
        record_idle(backend, CONFIG, args.output, duration=2.0)
    finally:
        backend.close()
    return {"ok": True, "video": args.output}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="verifier.api")
    parser.add_argument(
        "command",
        choices=["init", "observe", "practice_push", "final_push", "grade", "record_idle"],
    )
    parser.add_argument("--session-dir", default=str(DEFAULT_SESSION_DIR))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", type=float, default=0.0)
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--release-x", type=float, default=-0.1)
    parser.add_argument("--output", default=None)
    parser.add_argument("--clock", choices=("paused", "realtime"), default=CONFIG.runtime.clock)
    parser.add_argument(
        "--renderer",
        choices=("none", "warp_gl", "warp_camera", "ovrtx"),
        default=CONFIG.runtime.renderer,
    )
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "init":
            output = cmd_init(args)
        elif args.command == "observe":
            output = cmd_observe(args)
        elif args.command == "practice_push":
            output = _push_common(args, is_final=False)
        elif args.command == "final_push":
            output = _push_common(args, is_final=True)
        elif args.command == "record_idle":
            if not args.output:
                raise Rejected("record_idle requires --output")
            output = cmd_record_idle(args)
        else:
            output = cmd_grade(args)
    except Rejected as exc:
        json.dump(_public({"ok": False, "error": str(exc)}), sys.stdout)
        sys.stdout.write("\n")
        return
    except Exception as exc:
        json.dump(_public({"error": f"{type(exc).__name__}: {exc}"}), sys.stdout)
        sys.stdout.write("\n")
        raise SystemExit(2) from None
    json.dump(_public(output), sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
