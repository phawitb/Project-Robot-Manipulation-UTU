# Check our forward kinematics (Phase 1) against MuJoCo
# run: python tests/test_fk.py   (or: pytest tests)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from forward_kinematics import forward_kinematics
from inverse_kinematics import JOINT_LIMITS
from mujoco_arm import MujocoArm

# same test poses as in Phase 1
CASES = [
    ("Home", np.zeros(5)),
    ("Test Scene 1", np.deg2rad([0, -15, 15, 0, 0])),
    ("Test Scene 2", np.deg2rad([0, 45, -30, 0, 0])),
    ("Test Scene 3", np.deg2rad([30, -20, 30, 0, 0])),
    ("Test Scene 4", np.deg2rad([90, 30, -45, -30, 90])),
]


# mujoco_pose : tool position and rotation from MuJoCo for joint angles q
def mujoco_pose(arm, q):
    import mujoco
    arm.data.qpos[arm.qpos_ids] = q
    mujoco.mj_forward(arm.model, arm.data)
    R_base = arm.data.xmat[arm.base].reshape(3, 3)
    R_tool = arm.data.site_xmat[arm.tool].reshape(3, 3)
    return arm.tool_position(), R_base.T @ R_tool


def test_fk_matches_mujoco():
    arm = MujocoArm(np.zeros(5))
    rng = np.random.default_rng(0)
    poses = [q for _, q in CASES] + list(rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], (100, 5)))
    worst_p, worst_R = 0, 0
    for q in poses:
        T = forward_kinematics(q)
        p, R = mujoco_pose(arm, q)
        worst_p = max(worst_p, np.linalg.norm(T[:3, 3] - p))
        worst_R = max(worst_R, np.max(np.abs(T[:3, :3] - R)))
    print(f"FK vs MuJoCo on {len(poses)} poses: position {worst_p * 1000:.2e} mm, rotation {worst_R:.2e}")
    assert worst_p < 1e-6
    assert worst_R < 1e-6


if __name__ == "__main__":
    test_fk_matches_mujoco()
    print("all checks passed")
