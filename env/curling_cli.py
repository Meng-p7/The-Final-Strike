"""Agent-facing interface for the-final-strike (MuJoCo curling).

This is the ONLY interface an agent may use. It holds no physics parameters
and no scoring logic — every command is forwarded as a subprocess call to the
verifier backend, which owns the simulation and the hidden state.

CLI usage (from the repository root):
    uv run python env/curling_cli.py init --seed 42 --session-dir /tmp/s1
    uv run python env/curling_cli.py observe --session-dir /tmp/s1
    uv run python env/curling_cli.py practice_push \
        --force 8.0 --angle 0.0 --release-x -0.12 --session-dir /tmp/s1
    uv run python env/curling_cli.py final_push \
        --force 8.0 --angle 2.0 --release-x -0.12 --session-dir /tmp/s1

Python usage:
    from env.curling_cli import Session
    s = Session("/tmp/s1", seed=42)
    obs = s.observe()
    r = s.practice_push(force=8.0, angle=0.0, release_x=-0.12)
    g = s.final_push(force=8.0, angle=2.0, release_x=-0.12)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SESSION_DIR = Path(tempfile.gettempdir()) / f"the-final-strike-{getattr(os, 'getuid', lambda: os.getpid)()}"


def _call(command: str, session_dir: str, **params) -> dict:
    argv = [sys.executable, "-m", "verifier.api", command,
            "--session-dir", str(session_dir)]
    for key, val in params.items():
        argv += [f"--{key.replace('_', '-')}", str(val)]
    proc = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        message = proc.stderr.strip() or proc.stdout.strip() or "unknown verifier error"
        message = message.replace(str(session_dir), "<session>").replace("state.json", "<session-state>")
        raise RuntimeError(f"verifier rejected `{command}`: {message}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class Session:
    """One episode. `seed` initialises the hidden physics on first use."""

    def __init__(
        self,
        session_dir: str | Path | None = None,
        seed: int | None = None,
        clock: str = "paused",
        renderer: str = "warp_gl",
        device: str | None = None,
    ):
        self.session_dir = str(session_dir or DEFAULT_SESSION_DIR)
        if seed is not None:
            params = {"seed": int(seed), "clock": clock, "renderer": renderer}
            if device is not None:
                params["device"] = device
            _call("init", self.session_dir, **params)

    def observe(self) -> dict:
        return _call("observe", self.session_dir)

    def practice_push(self, force: float, angle: float, release_x: float) -> dict:
        return _call("practice_push", self.session_dir,
                     force=force, angle=angle, release_x=release_x)

    def final_push(self, force: float, angle: float, release_x: float) -> dict:
        return _call("final_push", self.session_dir,
                     force=force, angle=angle, release_x=release_x)

    def grade(self) -> dict:
        return _call("grade", self.session_dir)


def main() -> None:
    ap = argparse.ArgumentParser(prog="curling_cli",
                                 description="Agent interface for the-final-strike")
    ap.add_argument("command",
                    choices=["init", "observe", "practice_push", "final_push", "grade"])
    ap.add_argument("--session-dir", default=str(DEFAULT_SESSION_DIR))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", type=float, default=0.0)
    ap.add_argument("--angle", type=float, default=0.0)
    ap.add_argument("--release-x", type=float, default=-0.1)
    ap.add_argument("--clock", choices=("paused", "realtime"), default="paused")
    ap.add_argument("--renderer", choices=("none", "warp_gl", "warp_camera", "ovrtx"), default="warp_gl")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    params = {}
    if args.command == "init":
        params = {"seed": args.seed, "clock": args.clock, "renderer": args.renderer}
        if args.device is not None:
            params["device"] = args.device
    if args.command in ("practice_push", "final_push"):
        params.update(force=args.force, angle=args.angle, release_x=args.release_x)
    out = _call(args.command, args.session_dir, **params)
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
