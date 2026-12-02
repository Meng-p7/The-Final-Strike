"""Negative control: over-force release beside the red line causes a foul."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.curling_cli import Session


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session-dir", default=None)
    args = ap.parse_args()
    session_dir = args.session_dir or tempfile.mkdtemp(prefix="tfs-foul-")
    session = Session(session_dir, seed=args.seed)
    result = session.final_push(force=28.0, angle=0.0, release_x=-0.02)
    print(json.dumps({"seed": args.seed, "final": result,
                      "negative_confirmed": not result["grade"]["passed"],
                      "foul": result["grade"]["foul"]}, indent=2))
    raise SystemExit(0 if not result["grade"]["passed"] else 1)


if __name__ == "__main__":
    main()
