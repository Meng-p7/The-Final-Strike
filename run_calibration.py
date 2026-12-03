"""One-command calibration and cover renderer for the-final-strike.

Runs the public oracle and both negative controls on five fixed seeds,
writes results/check-report.json, and renders results/cover.png offscreen.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from oracle.solve import solve as oracle_solve
from verifier.api import _sample_hidden
from verifier.config import CONFIG
from verifier.scene_builder import build_model
from verifier.sim_runner import run_push

SEEDS = [0, 1, 2, 3, 4]


def _run_negative(script: str, seed: int) -> dict:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "negatives" / script), "--seed", str(seed)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed on seed {seed}: {proc.stderr or proc.stdout}")
    return json.loads(proc.stdout.strip())


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in (Path("/usr/share/fonts/truetype/dejavu") / name,
                 Path("/usr/share/fonts/dejavu") / name):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def render_cover(path: Path, seed: int = 0) -> None:
    hidden = _sample_hidden(seed)
    model, data, ids = build_model(CONFIG, hidden["friction_mu"], hidden["stone_mass"])
    renderer = mujoco.Renderer(model, 720, 1280)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.35, 0.0, 0.05]
    cam.distance = 3.25
    cam.azimuth = -125.0
    cam.elevation = -28.0
    saved = []

    def hook(_data, t):
        if not saved and t >= 1.75:
            renderer.update_scene(_data, camera=cam)
            saved.append(renderer.render().copy())

    run_push(model, data, ids, CONFIG, force=5.3, angle_deg=2.6,
             release_x=-0.22, tilt_deg=hidden["tilt_deg"], frame_hook=hook)
    if not saved:
        renderer.update_scene(data, camera=cam)
        saved.append(renderer.render().copy())
    image = Image.fromarray(saved[0]).convert("RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((38, 34, 690, 178), radius=18, fill=(8, 18, 32, 205))
    draw.text((66, 54), "AGENTS' PHYSICAL GAOKAO", font=_font(24, True), fill=(115, 210, 255, 255))
    draw.text((64, 90), "The Final Strike", font=_font(46, True), fill=(245, 250, 255, 255))
    draw.text((67, 146), "MuJoCo curling  |  3 practice pushes + 1 final push",
              font=_font(18), fill=(205, 220, 235, 255))
    draw.rounded_rectangle((930, 42, 1238, 104), radius=14, fill=(8, 18, 32, 190))
    draw.text((954, 59), f"CALIBRATION SEED {seed}", font=_font(20, True), fill=(245, 250, 255, 255))
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    renderer.close()


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    oracle_results = []
    negative_results = []
    for seed in SEEDS:
        oracle_results.append(oracle_solve(seed, verbose=False))
        negative_results.append({
            "seed": seed,
            "blind_guess": _run_negative("blind_guess.py", seed),
            "redline_foul": _run_negative("redline_foul.py", seed),
        })

    oracle_passes = sum(r["passed"] for r in oracle_results)
    blind_rejected = sum(not r["blind_guess"]["final"]["grade"]["passed"] for r in negative_results)
    foul_rejected = sum(not r["redline_foul"]["final"]["grade"]["passed"] for r in negative_results)
    accepted = oracle_passes == len(SEEDS) and blind_rejected == len(SEEDS) and foul_rejected == len(SEEDS)
    report = {
        "task_id": "the-final-strike",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "rules": {
            "practice_pushes": CONFIG.rules.max_practice,
            "final_pushes": CONFIG.rules.max_final,
            "target_xy": list(CONFIG.geometry.target_xy),
            "target_radius": CONFIG.geometry.target_radius,
            "redline_x": CONFIG.geometry.redline_x,
        },
        "oracle": oracle_results,
        "negatives": negative_results,
        "summary": {
            "oracle_passed": oracle_passes,
            "oracle_total": len(SEEDS),
            "oracle_pass_rate": oracle_passes / len(SEEDS),
            "blind_guess_rejected": blind_rejected,
            "redline_foul_rejected": foul_rejected,
            "negative_total": len(SEEDS),
            "accepted": accepted,
        },
    }
    (results_dir / "check-report.json").write_text(json.dumps(report, indent=2) + "\n")
    render_cover(results_dir / "cover.png", seed=SEEDS[0])
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {results_dir / 'check-report.json'}")
    print(f"wrote {results_dir / 'cover.png'}")
    raise SystemExit(0 if accepted else 1)


if __name__ == "__main__":
    main()
