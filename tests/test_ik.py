# Check the Jacobian and the IK solver (Phase 2) and the tool axis IK (Phase 3)
# run: python tests/test_ik.py   (or: pytest tests)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import mujoco
from forward_kinematics import forward_kinematics
from inverse_kinematics import JOINT_LIMITS, TOLERANCE, AXIS_TOLERANCE, solve_ik, solve_ik_tool, tool_axis
from jacobian import jacobian
from mujoco_arm import MujocoArm

HOME = np.deg2rad([0, -45, 45, 45, 0])   # every test starts here

# targets in mm (base frame), same as Phase 2
TARGETS = {
    "R1": [250, 0, 150],
    "R2": [200, 150, 100],
    "R3": [180, -180, 60],
    "R4": [300, 50, 20],
    "R5": [150, 0, 300],
    "L1": [-50, -200, 100],   # from HOME the base runs into its 110 deg limit
    "U1": [500, 0, 200],      # too far away
}
# targets for the tool pointing down (drawing on the table)
DOWN_TARGETS = [[200, 0, 50], [250, 50, 30], [150, -100, 40], [220, 80, 0]]

arm = MujocoArm(HOME)


def mujoco_position(q):
    arm.data.qpos[arm.qpos_ids] = q
    mujoco.mj_forward(arm.model, arm.data)
    return arm.tool_position()


# mujoco_jacobian : Jacobian from MuJoCo, turned into the base frame
def mujoco_jacobian(q):
    mujoco_position(q)
    jp = np.zeros((3, arm.model.nv))
    jr = np.zeros((3, arm.model.nv))
    mujoco.mj_jacSite(arm.model, arm.data, jp, jr, arm.tool)
    dof_ids = arm.model.jnt_dofadr[[arm.model.joint(n).id for n in
                                    ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]]]
    R = arm.data.xmat[arm.base].reshape(3, 3)
    return np.vstack([R.T @ jp[:, dof_ids], R.T @ jr[:, dof_ids]])


def test_jacobian():
    rng = np.random.default_rng(0)
    biggest = 0
    for q in rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], (100, 5)):
        biggest = max(biggest, np.max(np.abs(jacobian(q) - mujoco_jacobian(q))))
    print("biggest |J - J_mujoco| =", biggest)
    assert biggest < 1e-9


def test_position_ik():
    for name, target_mm in TARGETS.items():
        target = np.array(target_mm) / 1000
        q, status, errors = solve_ik(target, HOME)
        error = np.linalg.norm(mujoco_position(q) - target)
        print(f"{name} {target_mm}: {status}, {len(errors) - 1} iterations, MuJoCo error {error * 1000:.4f} mm")
        assert np.all(q >= JOINT_LIMITS[:, 0]) and np.all(q <= JOINT_LIMITS[:, 1])
        if name.startswith("R"):
            assert status == "converged" and error < TOLERANCE
        else:
            assert status != "converged"


def test_tool_axis_ik():
    down = np.array([0, 0, -1])
    for target_mm in DOWN_TARGETS:
        target = np.array(target_mm) / 1000
        q, status, errors = solve_ik_tool(target, HOME, axis=down)
        T = forward_kinematics(q)
        angle = np.arccos(np.clip(tool_axis(T) @ down, -1, 1))
        print(f"down {target_mm}: {status}, error {errors[-1] * 1000:.4f} mm, axis {np.rad2deg(angle):.3f} deg")
        assert status == "converged"
        assert np.linalg.norm(mujoco_position(q) - target) < TOLERANCE
        assert angle < AXIS_TOLERANCE
        assert q[4] == HOME[4]   # wrist_roll is not used


if __name__ == "__main__":
    test_jacobian()
    test_position_ik()
    test_tool_axis_ik()
    print("all checks passed")
