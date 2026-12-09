# IK for the SO-101 using damped least squares (DLS)
# target = tool position [x, y, z] in metres (base frame)
#
# Phase 2: position only.
# Phase 3: we can also ask the tool axis to point in a fixed direction
# (for drawing it points down, [0, 0, -1]).
import numpy as np
from forward_kinematics import forward_kinematics
from jacobian import jacobian

# joint limits in rad (from so101_new_calib.xml), one row = [min, max]
JOINT_LIMITS = np.array([
    [-1.91986, 1.91986],     # shoulder_pan
    [-1.74533, 1.74533],     # shoulder_lift
    [-1.69, 1.69],           # elbow_flex
    [-1.65806, 1.65806],     # wrist_flex
    [-2.74385, 2.84121],     # wrist_roll
])

# parameters
TOLERANCE = 0.0001                 # 0.1 mm
AXIS_TOLERANCE = np.deg2rad(0.5)   # rad
AXIS_WEIGHT = 0.05                 # m per rad, 1 deg of axis error ~ 0.9 mm
MAX_ITER = 200
DAMPING = 0.01                     # lambda
MAX_STEP = 0.2                     # rad, biggest joint change in one iteration
STUCK_ITER = 10
STUCK_TOL = 0.000001               # 0.001 mm


# dls_step : dq = J^T (J J^T + lambda^2 I)^-1 e
def dls_step(J, e):
    I = np.eye(len(e))
    return J.T @ np.linalg.inv(J @ J.T + DAMPING**2 * I) @ e


# tool_axis : direction the gripper points to (tool x-axis, base frame)
# wrist_roll turns around this axis, so wrist_roll does not change it
def tool_axis(T):
    return T[:3, 0]


# solve_ik : returns q, status and the position error (m) of every iteration
# status = "converged", "stuck" or "max_iterations"
# axis = None     -> only the position
# axis = [x,y,z]  -> also make the tool axis point in this direction
# use_roll=False  -> keep wrist_roll where it is (used when drawing)
def solve_ik(target, q0, axis=None, use_roll=True):
    target = np.array(target, dtype=float)
    q = np.clip(np.array(q0, dtype=float), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    if axis is not None:
        axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    n = 5 if use_roll else 4   # number of joints the solver may move

    errors = []   # position error
    costs = []    # position error + weighted axis error, used to see if we are stuck
    for i in range(MAX_ITER):
        T = forward_kinematics(q)
        e_pos = target - T[:3, 3]
        errors.append(np.linalg.norm(e_pos))

        angle = 0.0
        if axis is not None:
            a = tool_axis(T)
            angle = np.arccos(np.clip(a @ axis, -1, 1))
        costs.append(errors[i] + AXIS_WEIGHT * angle)

        # check if we can stop
        if errors[i] < TOLERANCE and angle < AXIS_TOLERANCE:
            return q, "converged", errors
        if i >= STUCK_ITER and costs[i - STUCK_ITER] - costs[i] < STUCK_TOL:
            return q, "stuck", errors

        J = jacobian(q)
        if axis is None:
            J_task = J[:3]   # only the position part
            e = e_pos
        else:
            # axis error = cross(a, axis). We only use the part of omega that tilts
            # the axis (P removes the roll around the axis, which we do not care about)
            P = np.eye(3) - np.outer(a, a)
            J_task = np.vstack([J[:3], AXIS_WEIGHT * P @ J[3:]])
            e = np.concatenate([e_pos, AXIS_WEIGHT * np.cross(a, axis)])

        dq = np.zeros(5)
        dq[:n] = dls_step(J_task[:, :n], e)

        # make the step smaller if it is too big
        if np.max(np.abs(dq)) > MAX_STEP:
            dq = dq * MAX_STEP / np.max(np.abs(dq))

        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])

    # used all the iterations
    errors.append(np.linalg.norm(target - forward_kinematics(q)[:3, 3]))
    return q, "max_iterations", errors
