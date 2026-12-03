"""Physics regression probes for the canonical USD scene and Newton solver."""
from __future__ import annotations

import argparse
import importlib.metadata
import json

import numpy as np

from .config import CONFIG, ROOT, SCENE_USD, Versions


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def validate_versions() -> dict:
    expected = Versions()
    packages = {
        "isaaclab": expected.isaaclab,
        "newton": expected.newton,
        "warp-lang": expected.warp,
        "mujoco-warp": expected.mujoco_warp,
    }
    actual = {name: _package_version(name) for name in packages}
    mismatches = {name: (packages[name], actual[name]) for name in packages if actual[name] != packages[name]}
    if mismatches:
        raise RuntimeError(f"Version lock mismatch: {mismatches}")
    return actual


def _load_model(device: str):
    import newton
    from newton.solvers import SolverMuJoCo

    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(SCENE_USD))
    return builder.finalize(device=device)


def _suffix_index(labels: list[str], suffix: str) -> int:
    matches = [i for i, label in enumerate(labels) if label.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {suffix!r}, found {matches}")
    return matches[0]


def validate_scene(device: str = "cpu") -> dict:
    model = _load_model(device)
    required_bodies = ["/stone", "/pusher_head", "/link_6"]
    required_shapes = ["/ice", "/stone_body", "/front_left", "/front_right"]
    for suffix in required_bodies:
        _suffix_index(model.body_label, suffix)
    for suffix in required_shapes:
        _suffix_index(model.shape_label, suffix)
    return {
        "body_count": model.body_count,
        "joint_count": model.joint_count,
        "shape_count": model.shape_count,
        "usd": str(SCENE_USD.relative_to(ROOT)),
    }


def run_free_slide(device: str = "cpu", mu: float = 0.15, mass: float = 0.60, speed: float = 1.0) -> dict:
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo

    model = _load_model(device)
    stone_body = _suffix_index(model.body_label, "/stone")
    stone_joint = next(i for i, kind in enumerate(model.joint_type.numpy()) if kind == newton.JointType.FREE)
    ice_shape = _suffix_index(model.shape_label, "/ice")
    stone_shape = _suffix_index(model.shape_label, "/stone_body")
    body_mass = model.body_mass.numpy()
    body_mass[stone_body] = mass
    wp.copy(model.body_mass, wp.array(body_mass, dtype=model.body_mass.dtype, device=model.device))
    friction = model.shape_material_mu.numpy()
    friction[ice_shape] = mu
    friction[stone_shape] = mu
    wp.copy(model.shape_material_mu, wp.array(friction, dtype=model.shape_material_mu.dtype, device=model.device))

    solver = SolverMuJoCo(
        model,
        use_mujoco_cpu=device == "cpu",
        use_mujoco_contacts=True,
        integrator="implicitfast",
        iterations=50,
        ls_iterations=20,
    )
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    q_start = int(model.joint_q_start.numpy()[stone_joint])
    qd_start = int(model.joint_qd_start.numpy()[stone_joint])
    joint_q = state_0.joint_q.numpy()
    joint_qd = state_0.joint_qd.numpy()
    joint_q[q_start : q_start + 7] = [0.5, 0.0, 0.0225, 0.0, 0.0, 0.0, 1.0]
    joint_qd[qd_start : qd_start + 6] = [speed, 0.0, 0.0, 0.0, 0.0, 0.0]
    wp.copy(state_0.joint_q, wp.array(joint_q, dtype=state_0.joint_q.dtype, device=model.device))
    wp.copy(state_0.joint_qd, wp.array(joint_qd, dtype=state_0.joint_qd.dtype, device=model.device))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    elapsed = 0.0
    dt = 0.001
    while elapsed < 5.0:
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
        elapsed += dt
        velocity = state_0.body_qd.numpy()[stone_body]
        if np.linalg.norm(velocity[:3]) < 0.005:
            break
    final_position = np.asarray(state_0.body_q.numpy()[stone_body], dtype=np.float64)[:3]
    measured = float(final_position[0] - 0.5)
    analytical = speed**2 / (2.0 * mu * CONFIG.randomization.gravity)
    return {
        "device": device,
        "mu": mu,
        "mass": mass,
        "speed": speed,
        "measured_distance": measured,
        "analytical_distance": analytical,
        "relative_error": abs(measured - analytical) / analytical,
        "elapsed": elapsed,
        "finite": bool(np.all(np.isfinite(state_0.body_q.numpy()))),
    }


def run_determinism(device: str = "cpu") -> dict:
    first = run_free_slide(device=device)
    second = run_free_slide(device=device)
    delta = abs(first["measured_distance"] - second["measured_distance"])
    return {"first": first, "second": second, "absolute_delta": delta, "passed": delta < 1e-5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = {
        "scene": validate_scene(args.device),
        "free_slide": run_free_slide(args.device),
        "determinism": run_determinism(args.device),
    }
    if not report["free_slide"]["finite"] or not report["determinism"]["passed"]:
        raise SystemExit(1)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
