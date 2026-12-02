"""Scene assembly for the-final-strike.

Builds the MuJoCo model with MjSpec:
  * i2rt_yam arm (local locked copy in verifier/assets) on a fixed pedestal
  * delivery-stick pusher with a shallow U-groove head at the tip
  * ice rink, red (hog) line, target house and the curling stone

Hidden physical parameters (ice friction, stone mass) are injected here;
the lateral ice tilt is applied at run time by sim_runner as a body force.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .config import Config

ASSET_XML = "verifier/assets/i2rt_yam/yam.xml"

# joint names of the 6 arm joints (fingers excluded from IK)
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]

# pusher geometry (metres)
STICK_LEN = 0.20          # grasp site -> tip plane
PLATE_HALF = (0.012, 0.085, 0.024)     # back plate of the U head
PRONG_HALF = (0.045, 0.012, 0.024)     # side prongs
PRONG_POS_Y = 0.088
PRONG_POS_X = 0.030
PRONG_YAW_DEG = 14.0                   # prongs flare outward (+x opening)


class SceneIds:
    def __init__(self, model: mujoco.MjModel):
        self.tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pusher_tip")
        self.frame_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "push_frame")
        self.front_sites = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s)
            for s in ("front_left", "front_right", "plate_left", "plate_right")
        ]
        self.stone_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "stone")
        self.stone_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "stone_free")
        self.stone_qpos = model.jnt_qposadr[self.stone_joint]
        self.stone_dof = model.jnt_dofadr[self.stone_joint]
        self.arm_joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
        self.arm_dofs = [model.jnt_dofadr[j] for j in self.arm_joints]
        self.arm_qpos = [model.jnt_qposadr[j] for j in self.arm_joints]
        # arm geoms excluding the pusher head (foul check uses bounding spheres
        # for the arm, and the exact front-edge sites for the pusher head)
        arm_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm")
        pusher_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pusher")
        self.arm_geoms = [
            g for g in range(model.ngeom)
            if _in_subtree(model, g, arm_body) and not _in_subtree(model, g, pusher_body)
        ]
        self.pusher_geoms = [
            g for g in range(model.ngeom) if _in_subtree(model, g, pusher_body)
        ]


def _in_subtree(model: mujoco.MjModel, geom_id: int, root_body: int) -> bool:
    b = model.geom_bodyid[geom_id]
    while b != 0:
        if b == root_body:
            return True
        b = model.body_parentid[b]
    return False


def _base_spec(cfg: Config) -> mujoco.MjSpec:
    """Arm + pusher stick + tip sites, no head yet (head frame needs the
    bootstrap orientation, see `bootstrap_head_quat`)."""
    spec = mujoco.MjSpec.from_file(ASSET_XML)
    g = cfg.geometry
    spec.option.timestep = cfg.sim.timestep
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.body("arm").pos = [g.arm_base_xy[0], g.arm_base_xy[1], g.arm_base_z]
    l6 = spec.body("link_6")
    pusher = l6.add_body(name="pusher", pos=[0, 0, 0.1347], quat=[1, 0, 0, -1])
    pusher.add_geom(
        name="stick", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.014, STICK_LEN / 2, 0], pos=[0, 0, STICK_LEN / 2],
        rgba=[0.15, 0.15, 0.18, 1], density=500,
    )
    pusher.add_site(name="pusher_tip", pos=[0, 0, STICK_LEN], size=[0.004],
                    rgba=[1, 0, 0, 1], group=4)
    return spec


def _ik_track(model, data, ids: SceneIds, target_pos, target_quat, iters, lam):
    """Damped least-squares IK (position + orientation) on the 6 arm joints."""
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    dof = ids.arm_dofs
    tgt_mat = np.zeros(9)
    mujoco.mju_quat2Mat(tgt_mat, target_quat)
    tgt_mat = tgt_mat.reshape(3, 3)
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        err_p = target_pos - data.site_xpos[ids.frame_site]
        cur_mat = data.site_xmat[ids.frame_site].reshape(3, 3)
        err_mat = tgt_mat @ cur_mat.T
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, err_mat.reshape(9))
        err_r = np.zeros(3)
        mujoco.mju_quat2Vel(err_r, q, 1.0)
        err = np.concatenate([err_p, err_r])
        if np.linalg.norm(err_p) < 2e-4 and np.linalg.norm(err_r) < 5e-3:
            break
        mujoco.mj_jacSite(model, data, jp, jr, ids.frame_site)
        J = np.vstack([jp[:, dof], jr[:, dof]])
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), err)
        n = np.linalg.norm(dq)
        if n > 0.15:
            dq *= 0.15 / n
        for i, qa in enumerate(ids.arm_qpos):
            lo, hi = model.jnt_range[ids.arm_joints[i]]
            data.qpos[qa] = np.clip(data.qpos[qa] + dq[i], lo, hi)
    mujoco.mj_forward(model, data)
    return data.qpos.copy()


def bootstrap_head_quat(cfg: Config) -> np.ndarray:
    """Solve a position-only IK for the parked tip pose and return the local
    quaternion for a head frame that is world-aligned in that pose."""
    spec = _base_spec(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key)
    ids = SceneIds(model)
    # frame_site does not exist yet; use tip site position-only
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pusher_tip")
    jp = np.zeros((3, model.nv))
    target = np.array([cfg.rules.ready_xy[0], cfg.rules.ready_xy[1], cfg.rules.tip_z])
    # continuation path from current tip to the ready pose
    mujoco.mj_forward(model, data)
    start = data.site_xpos[tip].copy()
    lam = 3e-3
    for alpha in np.linspace(0.05, 1.0, 20):
        tgt = start + alpha * (target - start)
        for _ in range(cfg.sim.ik_iters):
            mujoco.mj_forward(model, data)
            err = tgt - data.site_xpos[tip]
            if np.linalg.norm(err) < cfg.sim.ik_tol:
                break
            mujoco.mj_jacSite(model, data, jp, None, tip)
            J = jp[:, ids.arm_dofs]
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), err)
            n = np.linalg.norm(dq)
            if n > 0.1:
                dq *= 0.1 / n
            for i, qa in enumerate(ids.arm_qpos):
                lo, hi = model.jnt_range[ids.arm_joints[i]]
                data.qpos[qa] = np.clip(data.qpos[qa] + dq[i], lo, hi)
    mujoco.mj_forward(model, data)
    if np.linalg.norm(data.site_xpos[tip] - target) > 5e-3:
        raise RuntimeError("bootstrap IK failed to reach ready pose")
    r_body = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pusher")].reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, r_body.T.reshape(9))  # head frame: world-aligned at ready pose
    return quat


def build_model(cfg: Config, friction_mu: float, stone_mass: float):
    """Full scene with hidden parameters injected. Returns (model, data, ids)."""
    spec = _base_spec(cfg)
    g = cfg.geometry
    head_quat = bootstrap_head_quat(cfg)

    # ---- pusher head (U-groove), world-aligned frame at the ready pose ----
    pusher = spec.body("pusher")
    head = pusher.add_body(name="pusher_head", pos=[0, 0, STICK_LEN], quat=head_quat)
    head.add_site(name="push_frame", pos=[0, 0, 0], size=[0.004], rgba=[0, 1, 0, 1], group=4)
    yaw = np.radians(PRONG_YAW_DEG)
    pusher_geoms = [
        dict(name="head_plate", type=mujoco.mjtGeom.mjGEOM_BOX,
             size=list(PLATE_HALF), pos=[-PLATE_HALF[0], 0, 0], quat=[1, 0, 0, 0]),
        dict(name="prong_left", type=mujoco.mjtGeom.mjGEOM_BOX,
             size=list(PRONG_HALF), pos=[PRONG_POS_X, PRONG_POS_Y, 0],
             quat=[np.cos(yaw / 2), 0, 0, -np.sin(yaw / 2)]),
        dict(name="prong_right", type=mujoco.mjtGeom.mjGEOM_BOX,
             size=list(PRONG_HALF), pos=[PRONG_POS_X, -PRONG_POS_Y, 0],
             quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
        dict(name="head_neck", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
             size=[0.014, 0.05, 0], pos=[-0.01, 0, 0.055],
             quat=[1, 0, 0, 0]),
    ]
    for gd in pusher_geoms:
        gd.setdefault("rgba", [0.85, 0.55, 0.10, 1])
        gd.setdefault("density", 400)
        gd.setdefault("friction", [0.4, 0.005, 0.001])
        gd.setdefault("contype", 3)
        gd.setdefault("conaffinity", 3)
        head.add_geom(**gd)
    # exact front-edge markers of the U head (red-line foul check)
    head.add_site(name="front_left", pos=[0.077, 0.110, 0], size=[0.003],
                  rgba=[1, 1, 0, 1], group=4)
    head.add_site(name="front_right", pos=[0.077, -0.110, 0], size=[0.003],
                  rgba=[1, 1, 0, 1], group=4)
    head.add_site(name="plate_left", pos=[0.0, 0.085, 0], size=[0.003],
                  rgba=[1, 1, 0, 1], group=4)
    head.add_site(name="plate_right", pos=[0.0, -0.085, 0], size=[0.003],
                  rgba=[1, 1, 0, 1], group=4)

    world = spec.worldbody
    world.add_light(name="key_light", pos=[-0.8, -1.2, 2.8], dir=[0.3, 0.4, -1.0],
                    diffuse=[0.95, 0.97, 1.0], specular=[0.5, 0.5, 0.5])
    world.add_light(name="fill_light", pos=[1.8, 1.4, 1.8], dir=[-0.4, -0.3, -1.0],
                    diffuse=[0.8, 0.86, 1.0], intensity=0.6)
    # ---- ice rink ----
    x0, x1 = g.rink_x
    y0, y1 = g.rink_y
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    world.add_geom(name="ice", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.05],
                   pos=[cx, cy, -0.05],
                   rgba=[0.80, 0.88, 0.94, 1],
                   friction=[friction_mu, 0.02, 0.005], contype=1, conaffinity=1)
    # ground plane far below (safety net, non-colliding look)
    world.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=[6, 6, 0.1], pos=[0, 0, -0.101],
                   rgba=[0.25, 0.28, 0.32, 1], contype=0, conaffinity=0)
    # walls
    for name, pos, size in [
        ("wall_back", [x0, cy, g.wall_height / 2], [0.02, (y1 - y0) / 2, g.wall_height / 2]),
        ("wall_front", [x1, cy, g.wall_height / 2], [0.02, (y1 - y0) / 2, g.wall_height / 2]),
        ("wall_left", [cx, y0, g.wall_height / 2], [(x1 - x0) / 2, 0.02, g.wall_height / 2]),
        ("wall_right", [cx, y1, g.wall_height / 2], [(x1 - x0) / 2, 0.02, g.wall_height / 2]),
    ]:
        world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos,
                       rgba=[0.30, 0.34, 0.40, 1], friction=[0.3, 0.01, 0.001])
    # ---- red (hog) line ----
    world.add_geom(name="redline", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.006, (y1 - y0) / 2, 0.0008], pos=[g.redline_x, cy, 0.0008],
                   rgba=[0.85, 0.10, 0.10, 1], contype=0, conaffinity=0)
    # ---- target house ----
    tx, ty = g.target_xy
    for i, (r, rgba) in enumerate([
        (0.30, [0.92, 0.92, 0.95, 1]),
        (0.20, [0.20, 0.35, 0.75, 1]),
        (g.target_radius, [0.85, 0.10, 0.10, 1]),
    ]):
        world.add_geom(name=f"house_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[r, 0.0006 + i * 0.0004], pos=[tx, ty, 0.0006 + i * 0.0004],
                       rgba=rgba, contype=0, conaffinity=0)
    # ---- pedestal under the arm ----
    world.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.10, 0.10, g.arm_base_z / 2],
                   pos=[g.arm_base_xy[0], g.arm_base_xy[1], g.arm_base_z / 2],
                   rgba=[0.35, 0.35, 0.38, 1], contype=0, conaffinity=0)

    # ---- curling stone ----
    sx, sy = g.stone_start_xy
    stone = world.add_body(name="stone", pos=[sx, sy, g.stone_height / 2])
    stone.add_freejoint(name="stone_free")
    stone.add_geom(name="stone_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   size=[g.stone_radius, g.stone_height / 2], mass=stone_mass,
                   rgba=[0.55, 0.55, 0.60, 1],
                   friction=[friction_mu, 0.02, 0.005], contype=1, conaffinity=1)
    stone.add_geom(name="stone_band", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   size=[g.stone_radius * 0.55, g.stone_height * 0.5],
                   pos=[0, 0, g.stone_height * 0.55],
                   rgba=[0.75, 0.20, 0.15, 1], contype=0, conaffinity=0, density=0)

    model = spec.compile()
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key)
    data.ctrl[-1] = 0.02  # close gripper on the stick
    mujoco.mj_forward(model, data)
    ids = SceneIds(model)
    return model, data, ids
