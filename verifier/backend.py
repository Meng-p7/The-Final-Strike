"""Isaac Lab 3.0 + Newton/MJWarp backend for The Final Strike v2.

Heavy simulator imports are intentionally lazy so configuration, grading and
public-interface tests can run on machines without the CUDA/Isaac Lab stack.
"""
from __future__ import annotations

import argparse
import os
from contextlib import ExitStack
from typing import Any

import numpy as np

from .config import SCENE_USD, Config, Runtime


class BackendError(RuntimeError):
    pass


def _suffix_index(labels: list[str], suffix: str) -> int:
    matches = [i for i, label in enumerate(labels) if label == suffix or label.endswith(suffix)]
    if len(matches) != 1:
        raise BackendError(f"Expected one label ending with {suffix!r}, found {matches}")
    return matches[0]


def _set_array(dest: Any, index: int, value: Any) -> None:
    import warp as wp

    values = dest.numpy()
    values[index] = value
    wp.copy(dest, wp.array(values, dtype=dest.dtype, device=dest.device))


def _set_vector(dest: Any, indices: list[int], values: Any) -> None:
    import warp as wp

    array = dest.numpy()
    array[indices] = values
    wp.copy(dest, wp.array(array, dtype=dest.dtype, device=dest.device))


def _transform_parts(value: Any) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(value, "p") and hasattr(value, "q"):
        return np.asarray(value.p, dtype=np.float64), np.asarray(value.q, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    return array[:3], array[3:7]


def _quat_rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    quaternion = quaternion / np.linalg.norm(quaternion)
    xyz = quaternion[:3]
    w = quaternion[3]
    twice = 2.0 * np.cross(xyz, vector)
    return vector + w * twice + np.cross(xyz, twice)


class NewtonBackend:
    """Own one kit-less Isaac Lab simulation and its native Newton handles."""

    def __init__(self, cfg: Config, runtime: Runtime, hidden: dict[str, float]):
        self.cfg = cfg
        self.runtime = runtime
        self.hidden = hidden
        self._stack = ExitStack()
        self.sim = None
        self.model = None
        self.state = None
        self.control = None
        self.time = 0.0
        self._closed = False
        self._initialize()

    def _initialize(self) -> None:
        if not SCENE_USD.exists():
            raise BackendError(f"Canonical USD scene is missing: {SCENE_USD}")
        try:
            from isaaclab.app import add_launcher_args, launch_simulation
            from isaaclab.sim import SimulationCfg, SimulationContext
            from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager
        except ImportError as exc:
            raise BackendError(
                "Isaac Lab 3.0/Newton is not installed. Run `uv sync --frozen` on a supported machine."
            ) from exc

        parser = argparse.ArgumentParser(add_help=False)
        add_launcher_args(parser)
        args = parser.parse_args([])
        args.device = self.runtime.device
        args.physics = "newton_mjwarp"
        args.visualizer = {
            "warp_gl": "newton_gl",
            "ovrtx": "newton_rtx",
        }.get(self.runtime.renderer, "none")
        args.livestream = 0
        args.enable_cameras = self.runtime.renderer == "warp_camera"
        args.verbose = False
        args.info = False
        args.distributed = False

        use_cpu = self.runtime.device == "cpu"
        solver_cfg = MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            iterations=self.cfg.sim.solver_iterations,
            ls_iterations=self.cfg.sim.solver_ls_iterations,
            njmax=self.cfg.sim.njmax,
            nconmax=self.cfg.sim.nconmax,
            cone="elliptic",
            use_mujoco_contacts=True,
            use_mujoco_cpu=use_cpu,
            enable_multiccd=True,
            disable_sensors=True,
            update_data_interval=0,
        )
        physics_cfg = NewtonCfg(
            solver_cfg=solver_cfg,
            use_cuda_graph=self.runtime.device.startswith("cuda"),
            deterministic_mode="run_to_run" if self.runtime.device.startswith("cuda") else "not_guaranteed",
        )
        visualizer_cfgs = []
        if self.runtime.renderer in {"warp_gl", "ovrtx"}:
            from isaaclab_visualizers.newton import NewtonGLVisualizerCfg, NewtonRTXVisualizerCfg

            visualizer_type = NewtonGLVisualizerCfg if self.runtime.renderer == "warp_gl" else NewtonRTXVisualizerCfg
            visualizer_cfgs.append(
                visualizer_type(
                    headless=os.environ.get("TFS_VIEWER") != "1",
                    window_width=640,
                    window_height=360,
                    enable_picking=False,
                    streaming_view=False,
                )
            )
        sim_cfg = SimulationCfg(
            dt=self.cfg.sim.timestep,
            device=self.runtime.device,
            gravity=(0.0, 0.0, -self.cfg.randomization.gravity),
            physics=physics_cfg,
            visualizer_cfgs=visualizer_cfgs,
            render_interval=1,
        )

        self._stack.enter_context(launch_simulation(sim_cfg, args))
        self.sim = SimulationContext(sim_cfg)
        self._spawn_scene()
        self.sim.reset()
        self._newton_manager = NewtonManager
        self.model = NewtonManager.get_model()
        self.state = NewtonManager.get_state_0()
        self.control = NewtonManager.get_control()
        if self.model is None or self.state is None or self.control is None:
            raise BackendError("Newton backend did not publish model/state/control handles")
        self._resolve_indices()
        self._apply_hidden_parameters()
        self.reset()

    def _spawn_scene(self) -> None:
        import isaaclab.sim as sim_utils

        sim_utils.create_prim("/World/Scene", "Xform", usd_path=str(SCENE_USD))
        light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.85, 0.90, 1.0))
        light_cfg.func("/World/Light", light_cfg)
        if self.runtime.renderer in ("warp_camera", "ovrtx"):
            self._spawn_camera()

    def _spawn_camera(self) -> None:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.sensors.camera import CameraCfg
        from isaaclab.utils import instantiate

        if self.runtime.renderer == "ovrtx":
            from isaaclab_ov.renderers import OVRTXRendererCfg

            renderer_cfg = OVRTXRendererCfg()
        else:
            from isaaclab_newton.renderers import NewtonWarpRendererCfg

            renderer_cfg = NewtonWarpRendererCfg()
        camera_cfg = CameraCfg(
            prim_path="/World/Camera",
            update_period=0,
            width=640,
            height=360,
            data_types=["rgb"],
            renderer_cfg=renderer_cfg,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=10.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 100.0),
            ),
        )
        self.camera = instantiate(camera_cfg)
        self.camera.set_world_poses_from_view(
            torch.tensor([[0.35, -3.0, 2.2]], device=self.sim.device),
            torch.tensor([[0.35, 0.0, 0.05]], device=self.sim.device),
        )

    def _resolve_indices(self) -> None:
        import newton

        self.pusher_head_body = _suffix_index(self.model.body_label, "/pusher_head")
        self.stone_body = _suffix_index(self.model.body_label, "/stone")
        self.arm_joint_indices = [
            _suffix_index(self.model.joint_label, f"/joint{i}") for i in range(1, 7)
        ]
        self.left_finger_joint = _suffix_index(self.model.joint_label, "/left_finger")
        self.right_finger_joint = _suffix_index(self.model.joint_label, "/right_finger")
        free_joints = [i for i, kind in enumerate(self.model.joint_type.numpy()) if kind == newton.JointType.FREE]
        if len(free_joints) != 1:
            raise BackendError(f"Expected one free joint for the stone, found {free_joints}")
        self.stone_joint = free_joints[0]
        q_start = self.model.joint_q_start.numpy()
        qd_start = self.model.joint_qd_start.numpy()
        target_start = self.model.joint_target_q_start.numpy()
        self.stone_qpos_start = int(q_start[self.stone_joint])
        self.stone_dof_start = int(qd_start[self.stone_joint])
        self.arm_qpos_indices = [int(q_start[i]) for i in self.arm_joint_indices]
        self.arm_target_indices = [int(target_start[i]) for i in self.arm_joint_indices]
        self.left_finger_qpos = int(q_start[self.left_finger_joint])
        self.right_finger_qpos = int(q_start[self.right_finger_joint])
        self.left_finger_target = int(target_start[self.left_finger_joint])
        self.right_finger_target = int(target_start[self.right_finger_joint])
        self.front_shapes = [
            _suffix_index(self.model.shape_label, f"/{name}")
            for name in ("front_left", "front_right", "plate_left", "plate_right")
        ]
        self.ice_shape = _suffix_index(self.model.shape_label, "/ice")
        self.stone_shape = _suffix_index(self.model.shape_label, "/stone_body")
        shape_flags = self.model.shape_flags.numpy()
        self.arm_shapes = [
            i
            for i, label in enumerate(self.model.shape_label)
            if "/arm" in label
            and "/pusher" not in label
            and not (int(shape_flags[i]) & int(newton.ShapeFlags.SITE))
        ]

    def _apply_hidden_parameters(self) -> None:
        import newton
        import warp as wp

        mass = self.model.body_mass.numpy()
        mass[self.stone_body] = self.hidden["stone_mass"]
        wp.copy(self.model.body_mass, wp.array(mass, dtype=self.model.body_mass.dtype, device=self.model.device))
        mu = self.model.shape_material_mu.numpy()
        mu[self.ice_shape] = self.hidden["friction_mu"]
        mu[self.stone_shape] = self.hidden["friction_mu"]
        wp.copy(self.model.shape_material_mu, wp.array(mu, dtype=self.model.shape_material_mu.dtype, device=self.model.device))
        self._newton_manager.add_model_change(
            newton.ModelFlags.BODY_INERTIAL_PROPERTIES | newton.ModelFlags.SHAPE_PROPERTIES
        )

    def reset(self) -> None:
        import warp as wp

        self.sim.reset(soft=True)
        self.state = self._newton_manager.get_state_0()
        self.control = self._newton_manager.get_control()
        joint_q = self.state.joint_q.numpy()
        joint_qd = self.state.joint_qd.numpy()
        home = [0.0, 0.222301073, 0.639578158, -1.50092521, 0.0, 0.0]
        for index, value in zip(self.arm_qpos_indices, home, strict=True):
            joint_q[index] = value
        joint_q[self.left_finger_qpos] = 0.0
        joint_q[self.right_finger_qpos] = 0.0
        joint_q[self.stone_qpos_start : self.stone_qpos_start + 7] = [
            self.cfg.geometry.stone_start_xy[0],
            self.cfg.geometry.stone_start_xy[1],
            self.cfg.geometry.stone_height / 2,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
        joint_qd.fill(0.0)
        wp.copy(self.state.joint_q, wp.array(joint_q, dtype=self.state.joint_q.dtype, device=self.state.joint_q.device))
        wp.copy(self.state.joint_qd, wp.array(joint_qd, dtype=self.state.joint_qd.dtype, device=self.state.joint_qd.device))
        self.state.clear_forces()
        self.command_joint_positions(home, gripper=0.02)
        self._newton_manager.invalidate_fk()
        self.sim.forward()
        self.time = 0.0

    def command_joint_positions(self, joint_positions: list[float], gripper: float = 0.02) -> None:
        import warp as wp

        targets = self.control.joint_target_q.numpy()
        for index, value in zip(self.arm_target_indices, joint_positions, strict=True):
            targets[index] = value
        targets[self.left_finger_target] = gripper
        targets[self.right_finger_target] = 0.0
        wp.copy(
            self.control.joint_target_q,
            wp.array(targets, dtype=self.control.joint_target_q.dtype, device=self.control.joint_target_q.device),
        )
        self.control.joint_target_qd.zero_()

    def apply_tilt_force(self) -> None:
        import warp as wp

        force = self.state.body_f.numpy()
        force[self.stone_body, :3] = [
            0.0,
            self.hidden["stone_mass"] * self.cfg.randomization.gravity * np.sin(np.deg2rad(self.hidden["tilt_deg"])),
            0.0,
        ]
        force[self.stone_body, 3:] = 0.0
        wp.copy(self.state.body_f, wp.array(force, dtype=self.state.body_f.dtype, device=self.state.body_f.device))

    def set_stone_pose(self, position: list[float] | np.ndarray, quaternion: list[float] | np.ndarray | None = None) -> None:
        import warp as wp

        quat = np.asarray(quaternion if quaternion is not None else [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        joint_q = self.state.joint_q.numpy()
        joint_q[self.stone_qpos_start : self.stone_qpos_start + 7] = [*position, *quat]
        wp.copy(self.state.joint_q, wp.array(joint_q, dtype=self.state.joint_q.dtype, device=self.state.joint_q.device))
        self._newton_manager.invalidate_fk()
        self.sim.forward()

    def set_stone_velocity(self, velocity: list[float] | np.ndarray) -> None:
        import warp as wp

        body_qd = self.state.body_qd.numpy()
        body_qd[self.stone_body] = [*velocity, 0.0, 0.0, 0.0]
        wp.copy(self.state.body_qd, wp.array(body_qd, dtype=self.state.body_qd.dtype, device=self.state.body_qd.device))
        joint_qd = self.state.joint_qd.numpy()
        joint_qd[self.stone_dof_start : self.stone_dof_start + 6] = [*velocity, 0.0, 0.0, 0.0]
        wp.copy(self.state.joint_qd, wp.array(joint_qd, dtype=self.state.joint_qd.dtype, device=self.state.joint_qd.device))

    def step(self) -> None:
        self.sim.step(render=False)
        self.state = self._newton_manager.get_state_0()
        self.control = self._newton_manager.get_control()
        self.time += self.cfg.sim.timestep

    def body_pose(self, body_index: int) -> tuple[np.ndarray, np.ndarray]:
        return _transform_parts(self.state.body_q.numpy()[body_index])

    def shape_position(self, shape_index: int) -> np.ndarray:
        body_index = int(self.model.shape_body.numpy()[shape_index])
        shape_position, _ = _transform_parts(self.model.shape_transform.numpy()[shape_index])
        if body_index < 0:
            return shape_position
        body_position, body_quaternion = _transform_parts(self.state.body_q.numpy()[body_index])
        return np.asarray(body_position + _quat_rotate(body_quaternion, shape_position), dtype=np.float64)

    def pusher_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.body_pose(self.pusher_head_body)

    def stone_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.body_pose(self.stone_body)

    def stone_velocity(self) -> float:
        velocity = self.state.body_qd.numpy()[self.stone_body]
        return float(np.linalg.norm(np.asarray(velocity[:3], dtype=np.float64)))

    def max_arm_x(self) -> float:
        edges = [self.shape_position(index)[0] for index in self.front_shapes]
        radii = self.model.shape_collision_radius.numpy()
        edges.extend(self.shape_position(index)[0] + float(radii[index]) for index in self.arm_shapes)
        return float(max(edges))

    def capture_rgb(self) -> np.ndarray | None:
        if self.runtime.renderer == "none":
            return None
        if self.runtime.renderer == "warp_camera":
            self.camera.update(dt=0.0)
            output = self.camera.data.output["rgb"]
            raw = output.torch if hasattr(output, "torch") else output
            frame = raw[0].detach().cpu().numpy()
            if np.issubdtype(frame.dtype, np.floating):
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            return frame
        visualizers = [viz for viz in self.sim.visualizers if hasattr(viz, "render_rgb_array")]
        if not visualizers:
            raise BackendError("No capture-capable Newton GL visualizer is active")
        self.sim.render()
        frame = visualizers[0].render_rgb_array()
        if frame is None:
            raise BackendError("Newton GL visualizer returned no frame")
        return np.asarray(frame)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stack.close()
