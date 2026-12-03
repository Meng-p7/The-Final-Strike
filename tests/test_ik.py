from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp
from newton.solvers import SolverMuJoCo

from verifier.config import CONFIG, SCENE_USD
from verifier.controller import PushController


@pytest.mark.integration
def test_ik_reaches_ready_pose_from_canonical_usd():
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(SCENE_USD))
    model = builder.finalize(device="cpu")
    state = model.state()
    joint_labels = model.joint_label
    arm_joints = [
        next(i for i, label in enumerate(joint_labels) if label.endswith(f"/joint{number}"))
        for number in range(1, 7)
    ]
    q_start = model.joint_q_start.numpy()
    head_body = next(i for i, label in enumerate(model.body_label) if label.endswith("/pusher_head"))
    home = [0.0, 0.222301073, 0.639578158, -1.50092521, 0.0, 0.0]
    joint_q = state.joint_q.numpy()
    for joint_index, value in zip(arm_joints, home, strict=True):
        joint_q[int(q_start[joint_index])] = value
    wp.copy(state.joint_q, wp.array(joint_q, dtype=float, device="cpu"))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    backend = SimpleNamespace(
        model=model,
        state=state,
        arm_joint_indices=arm_joints,
        arm_qpos_indices=[int(q_start[i]) for i in arm_joints],
        pusher_head_body=head_body,
    )
    controller = PushController(backend, CONFIG)
    solution = controller.solve_ik(np.array([-0.55, 0.0, 0.024]), 0.0)
    np.testing.assert_allclose(solution, home, atol=1e-3)
