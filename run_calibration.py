"""Run oracle/negative calibration and render the v2 cover frame."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from oracle.solve import solve as oracle_solve  # noqa: E402
from verifier.api import _sample_hidden  # noqa: E402
from verifier.backend import NewtonBackend  # noqa: E402
from verifier.config import CONFIG, Runtime  # noqa: E402
from verifier.controller import PushController  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def _run_negative(script: str, seed: int) -> dict:
    process = subprocess.run(
        [sys.executable, str(ROOT / "negatives" / script), "--seed", str(seed)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if process.returncode != 0:
        raise RuntimeError(f"{script} failed on seed {seed}: {process.stderr or process.stdout}")
    return json.loads(process.stdout.strip())


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in (Path("/usr/share/fonts/truetype/dejavu") / name, Path("/usr/share/fonts/dejavu") / name):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def render_cover(path: Path, seed: int = 0, device: str | None = None) -> None:
    hidden = _sample_hidden(seed)
    runtime = Runtime(clock="paused", renderer="warp_gl", device=device or CONFIG.runtime.device)
    backend = NewtonBackend(CONFIG, runtime, hidden)
    saved: list[Image.Image] = []
    try:
        controller = PushController(backend, CONFIG)

        def frame_hook(simulation_time: float) -> None:
            if not saved and simulation_time >= 1.75:
                frame = backend.capture_rgb()
                if frame is not None:
                    saved.append(Image.fromarray(frame).convert("RGB"))

        controller.run_push(5.3, 2.6, -0.22, frame_hook=frame_hook)
    finally:
        backend.close()
    if not saved:
        raise RuntimeError("cover renderer did not capture a frame")
    image = saved[0]
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((38, 34, 690, 178), radius=18, fill=(8, 18, 32, 205))
    draw.text((66, 54), "AGENTS' PHYSICAL GAOKAO", font=_font(24, True), fill=(115, 210, 255, 255))
    draw.text((64, 90), "The Final Strike", font=_font(46, True), fill=(245, 250, 255, 255))
    draw.text((67, 146), "Newton + OpenUSD  |  3 practice pushes + 1 final push",
              font=_font(18), fill=(205, 220, 235, 255))
    draw.rounded_rectangle((930, 42, 1238, 104), radius=14, fill=(8, 18, 32, 190))
    draw.text((954, 59), f"CALIBRATION SEED {seed}", font=_font(20, True), fill=(245, 250, 255, 255))
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="Isaac Lab device, for example cuda:0 or cpu")
    parser.add_argument("--skip-cover", action="store_true")
    args = parser.parse_args()
    if args.device is not None:
        os.environ["TFS_DEVICE"] = args.device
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
    oracle_passes = sum(result["passed"] for result in oracle_results)
    blind_rejected = sum(not result["blind_guess"]["final"]["grade"]["passed"] for result in negative_results)
    foul_rejected = sum(not result["redline_foul"]["final"]["grade"]["passed"] for result in negative_results)
    accepted = oracle_passes == len(SEEDS) and blind_rejected == len(SEEDS) and foul_rejected == len(SEEDS)
    report = {
        "task_id": "the-final-strike",
        "generated_at": datetime.now(UTC).isoformat(),
        "stack": {
            "isaaclab": CONFIG.versions.isaaclab,
            "newton": CONFIG.versions.newton,
            "warp": CONFIG.versions.warp,
            "mujoco_warp": CONFIG.versions.mujoco_warp,
        },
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
    (results_dir / "check-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.skip_cover:
        render_cover(results_dir / "cover.png", seed=SEEDS[0], device=args.device)
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {results_dir / 'check-report.json'}")
    raise SystemExit(0 if accepted else 1)


if __name__ == "__main__":
    main()
