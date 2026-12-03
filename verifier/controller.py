"""Backend-neutral push state machine for The Final Strike v2."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .backend import NewtonBackend
from .config import Config

CONTACT_OFFSET = 0.003


def _min_jerk(t: float, duration: float) -> float:
    s = np.clip(t / duration, 0.0, 1.0)
    return float(10 * s**3 - 15 * s**4 + 6 * s**5)


class PushController:
    def __init__(self, backend: NewtonBackend, cfg: Config):
        self.backend = backend
        self.cfg = cfg
        self._wall_start = 0.0
        self._setup_ik()

    def _setup_ik(self) -> None:
        import warp as wp
        from newton import ik

        model = self.backend.model
        mask = np.zeros(model.joint_dof_count, dtype=bool)
        qd_start = model.joint_qd_start.numpy()
        for joint_index in self.backend.arm_joint_indices:
            start = int(qd_start[joint_index])
            end = int(qd_start[joint_index + 1]) if joint_index + 1 < len(qd_start) else model.joint_dof_count
            mask[start:end] = True
        self._target_positions = wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device=model.device)
        self._target_rotations = wp.array([wp.vec4(0.0, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=model.device)
        objectives = [
            ik.IKObjectivePosition(
                link_index=self.backend.pusher_head_body,
                link_offset=wp.vec3(0.0, 0.0, 0.0),
                target_positions=self._target_positions,
            ),
            ik.IKObjectiveRotation(
                link_index=self.backend.pusher_head_body,
                link_offset_rotation=wp.quat_identity(),
                target_rotations=self._target_rotations,
            ),
        ]
        self._ik_solver = ik.IKSolver(
            model=model,
            n_problems=1,
            objectives=objectives,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
            sampler=ik.IKSampler.NONE,
            lambda_initial=self.cfg.sim.ik_lambda,
            joint_dof_mask=wp.array(mask, dtype=wp.bool, device=model.device),
        )
        self._ik_joint_q = wp.array(
            self.backend.state.joint_q.numpy().reshape(1, -1),
            dtype=float,
            device=model.device,
        )
        self._joint_lower = model.joint_limit_lower.numpy()
        self._joint_upper = model.joint_limit_upper.numpy()

    def solve_ik(self, target_position: np.ndarray, yaw_deg: float) -> list[float]:
        import warp as wp

        current = self.backend.state.joint_q.numpy().reshape(1, -1)
        wp.copy(self._ik_joint_q, wp.array(current, dtype=float, device=self.backend.model.device))
        wp.copy(
            self._target_positions,
            wp.array([wp.vec3(*target_position.tolist())], dtype=wp.vec3, device=self.backend.model.device),
        )
        yaw = np.deg2rad(yaw_deg)
        wp.copy(
            self._target_rotations,
            wp.array(
                [wp.vec4(0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))],
                dtype=wp.vec4,
                device=self.backend.model.device,
            ),
        )
        self._ik_solver.step(self._ik_joint_q, self._ik_joint_q, iterations=self.cfg.sim.ik_iters_track)
        solution = self._ik_joint_q.numpy()[0]
        values = []
        for joint_index, qpos_index in zip(
            self.backend.arm_joint_indices, self.backend.arm_qpos_indices, strict=True
        ):
            value = float(solution[qpos_index])
            lower = float(self._joint_lower[joint_index])
            upper = float(self._joint_upper[joint_index])
            values.append(float(np.clip(value, lower, upper)))
        return values

    def run_push(
        self,
        force: float,
        angle_deg: float,
        release_x: float,
        frame_hook: Callable[[float], None] | None = None,
    ) -> dict:
        cfg = self.cfg
        rules = cfg.rules
        dt = cfg.sim.timestep
        self.backend.reset()
        self._wall_start = time.monotonic()
        angle = np.deg2rad(angle_deg)
        direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)
        stone_start = np.array(cfg.geometry.stone_start_xy, dtype=np.float64)
        tip_z = rules.tip_z
        start = stone_start - direction * (cfg.geometry.stone_radius + rules.runup_gap)
        start3 = np.array([start[0], start[1], tip_z], dtype=np.float64)
        mass = float(self.backend.hidden["stone_mass"])
        acceleration = force / mass
        foul = False
        max_arm_x = -np.inf

        def step_to(target_position: np.ndarray) -> None:
            nonlocal foul, max_arm_x
            joint_positions = self.solve_ik(target_position, angle_deg)
            self.backend.command_joint_positions(joint_positions)
            self.backend.apply_tilt_force()
            self.backend.step()
            if self.backend.runtime.clock == "realtime":
                lag = self.backend.time - (time.monotonic() - self._wall_start)
                if lag > 0:
                    time.sleep(lag)
            edge = self.backend.max_arm_x()
            max_arm_x = max(max_arm_x, edge)
            foul = foul or edge >= cfg.geometry.redline_x
            if frame_hook is not None:
                frame_hook(self.backend.time)

        current_position, _ = self.backend.pusher_pose()
        align_steps = int(rules.align_time / dt)
        for index in range(align_steps):
            alpha = _min_jerk(index * dt, rules.align_time)
            step_to(current_position + alpha * (start3 - current_position))

        push_time = 0.0
        while True:
            distance = 0.5 * acceleration * push_time**2
            target = start3 + np.array([distance * direction[0], distance * direction[1], 0.0])
            step_to(target)
            stone_distance = max(0.0, distance - CONTACT_OFFSET)
            stone_position = stone_start + stone_distance * direction
            self.backend.set_stone_pose([stone_position[0], stone_position[1], cfg.geometry.stone_height / 2])
            self.backend.set_stone_velocity([0.0, 0.0, 0.0])
            tip_position, _ = self.backend.pusher_pose()
            if tip_position[0] >= release_x:
                break
            push_time += dt
            if push_time > 6.0:
                raise RuntimeError("push phase timed out")

        release_speed = acceleration * push_time
        self.backend.set_stone_velocity([release_speed * direction[0], release_speed * direction[1], 0.0])
        tip_position, _ = self.backend.pusher_pose()
        brake_distance = float((tip_position[0] - start[0]) * direction[0] + (tip_position[1] - start[1]) * direction[1])
        brake_time = release_speed / rules.brake_decel
        elapsed = 0.0
        while release_speed - rules.brake_decel * elapsed > 0.0:
            distance = brake_distance + release_speed * elapsed - 0.5 * rules.brake_decel * elapsed**2
            lift = 0.06 * np.clip(elapsed / max(brake_time, 1e-9), 0.0, 1.0)
            target = start3 + np.array([distance * direction[0], distance * direction[1], lift])
            step_to(target)
            elapsed += dt
        hold_distance = brake_distance + 0.5 * release_speed**2 / rules.brake_decel
        hold = start3 + np.array([hold_distance * direction[0], hold_distance * direction[1], 0.06])

        slide_time = 0.0
        rest_time = 0.0
        while slide_time < rules.slide_timeout:
            step_to(hold)
            slide_time += dt
            if self.backend.stone_velocity() < rules.rest_speed:
                rest_time += dt
                if rest_time >= rules.rest_hold:
                    break
            else:
                rest_time = 0.0

        stone_position, _ = self.backend.stone_pose()
        return {
            "x": float(stone_position[0]),
            "y": float(stone_position[1]),
            "foul": bool(foul),
            "max_arm_x": float(max_arm_x),
            "v_release": float(release_speed),
            "slide_time": float(slide_time),
            "force": float(force),
            "angle_deg": float(angle_deg),
            "release_x": float(release_x),
        }
