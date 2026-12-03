"""Physics / control loop for one push of the-final-strike.

Sequence per push (see task.md):
  ALIGN  — pusher retreats behind the stone, aligned to `-angle`
  PUSH   — accelerates along the `+angle` diagonal with a = force / m_stone
  BRAKE  — at `release_x` the servo slams on the maximum braking deceleration
  SLIDE  — stone glides freely (ice friction + hidden lateral tilt) to rest

The red-line foul is latched whenever any arm/pusher geom crosses x >= 0.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .config import Config
from .scene_builder import SceneIds, _ik_track

ARM_CTRL = slice(0, 6)  # first six actuators are the arm joints


def _min_jerk(t: float, T: float) -> float:
    s = np.clip(t / T, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class PushResult(dict):
    pass


def run_push(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ids: SceneIds,
    cfg: Config,
    force: float,
    angle_deg: float,
    release_x: float,
    tilt_deg: float = 0.0,
    frame_hook=None,
) -> PushResult:
    g = cfg.geometry
    rules = cfg.rules
    sim = cfg.sim
    dt = model.opt.timestep

    angle = np.radians(angle_deg)
    d = np.array([np.cos(angle), np.sin(angle)])  # push direction (unit)
    target_quat = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])

    stone0 = np.array(g.stone_start_xy)
    tip_z = rules.tip_z
    s0 = np.array([stone0[0] - d[0] * (g.stone_radius + rules.runup_gap),
                   stone0[1] - d[1] * (g.stone_radius + rules.runup_gap), tip_z])

    # hidden lateral tilt -> constant world-y force on the stone
    tilt = np.radians(tilt_deg)
    m_stone = model.body_mass[ids.stone_body]
    lat_force = m_stone * 9.81 * np.sin(tilt)

    foul = False
    max_arm_x = -np.inf
    v_release = 0.0
    t = 0.0

    def step_to(target_pos, n_steps=1):
        nonlocal foul, max_arm_x, t
        for _ in range(n_steps):
            q = _ik_track(model, data, ids, target_pos, target_quat,
                          sim.ik_iters_track, sim.ik_lambda)
            data.ctrl[ARM_CTRL] = q[ids.arm_qpos]
            data.ctrl[-1] = 0.02  # gripper holds the stick
            data.xfrc_applied[ids.stone_body] = [0.0, lat_force, 0.0, 0.0, 0.0, 0.0]
            mujoco.mj_step(model, data)
            t += dt
            x_edge = max(
                [data.site_xpos[s][0] for s in ids.front_sites]
                + [data.geom_xpos[gid][0] + model.geom_rbound[gid] for gid in ids.arm_geoms]
            )
            if x_edge > max_arm_x:
                max_arm_x = x_edge
            if x_edge >= g.redline_x:
                foul = True
            if frame_hook is not None:
                frame_hook(data, t)

    # ---------- ALIGN ----------
    mujoco.mj_forward(model, data)
    p_start = data.site_xpos[ids.tip_site].copy()
    T = rules.align_time
    n = int(T / dt)
    for k in range(n):
        s = _min_jerk(k * dt, T)
        step_to(p_start + s * (s0 - p_start))

    # ---------- PUSH ----------
    accel = force / m_stone
    t_push = 0.0
    max_push_time = 6.0
    while True:
        s = 0.5 * accel * t_push**2
        step_to(s0 + s * np.array([d[0], d[1], 0.0]))
        tip_x = data.site_xpos[ids.tip_site][0]
        if tip_x >= release_x:
            break
        t_push += dt
        if t_push > max_push_time:
            raise RuntimeError("push phase timed out (servo stuck?)")
    v_release = accel * t_push

    # Release the stone with the analytic tangential speed of the pusher.
    # The U-head then lifts clear while braking; collision masks model the
    # mechanical release so no second impulse leaks into the free slide.
    data.qvel[ids.stone_dof:ids.stone_dof + 3] = [v_release * d[0], v_release * d[1], 0.0]
    data.qvel[ids.stone_dof + 3:ids.stone_dof + 6] = 0.0
    data.qpos[ids.stone_qpos + 3:ids.stone_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    for gid in ids.pusher_geoms:
        model.geom_contype[gid] = 2
        model.geom_conaffinity[gid] = 2
    mujoco.mj_forward(model, data)

    # measured curvilinear coordinate of the tip along d
    tip = data.site_xpos[ids.tip_site]
    s_brake = float((tip[0] - s0[0]) * d[0] + (tip[1] - s0[1]) * d[1])

    # ---------- BRAKE ----------
    t_brake = 0.0
    brake_time = v_release / rules.brake_decel
    while v_release - rules.brake_decel * t_brake > 0.0:
        s = s_brake + v_release * t_brake - 0.5 * rules.brake_decel * t_brake**2
        lift = 0.06 * np.clip(t_brake / max(brake_time, 1e-9), 0.0, 1.0)
        step_to(s0 + s * np.array([d[0], d[1], 0.0]) + np.array([0.0, 0.0, lift]))
        t_brake += dt
    hold = s0 + (s_brake + 0.5 * v_release**2 / rules.brake_decel) * np.array([d[0], d[1], 0.0])
    hold[2] += 0.06

    # ---------- SLIDE ----------
    def stone_speed() -> float:
        return float(np.linalg.norm(data.qvel[ids.stone_dof : ids.stone_dof + 3]))
    t_slide = 0.0
    t_rest = 0.0
    while t_slide < rules.slide_timeout:
        step_to(hold)
        t_slide += dt
        if stone_speed() < rules.rest_speed:
            t_rest += dt
            if t_rest >= rules.rest_hold:
                break
        else:
            t_rest = 0.0

    data.xfrc_applied[ids.stone_body] = np.zeros(6)
    mujoco.mj_forward(model, data)
    sx, sy = float(data.qpos[ids.stone_qpos]), float(data.qpos[ids.stone_qpos + 1])
    return PushResult(
        x=sx, y=sy, foul=foul, max_arm_x=float(max_arm_x),
        v_release=float(v_release), slide_time=t_slide,
        force=force, angle_deg=angle_deg, release_x=release_x,
    )
