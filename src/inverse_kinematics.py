# IK for the SO-101 using damped least squares (DLS)
# target = tool position [x, y, z] in metres (base frame)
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
TOLERANCE = 0.0001    # 0.1 mm
MAX_ITER = 200
DAMPING = 0.01        # lambda
MAX_STEP = 0.2        # rad, biggest joint change in one iteration
STUCK_ITER = 10
STUCK_TOL = 0.000001  # 0.001 mm

# dls_step : dq = J^T (J J^T + lambda^2 I)^-1 e
def dls_step(J, e, damping=DAMPING):
    I = np.eye(len(e))
    dq = J.T @ np.linalg.inv(J @ J.T + damping**2 * I) @ e
    return dq

# solve_ik : returns q, status and the error (m) of every iteration
# status = "converged", "stuck" or "max_iterations"
def solve_ik(target, q0, use_limits=True):
    target = np.array(target)
    q = np.array(q0, dtype=float)
    low = JOINT_LIMITS[:, 0]
    high = JOINT_LIMITS[:, 1]
    if use_limits:
        q = np.clip(q, low, high)

    errors = []
    for i in range(MAX_ITER):
        p = forward_kinematics(q)[:3, 3]
        e = target - p
        errors.append(np.linalg.norm(e))

        # check if we can stop
        if errors[i] < TOLERANCE:
            return q, "converged", errors
        if i >= STUCK_ITER and errors[i - STUCK_ITER] - errors[i] < STUCK_TOL:
            return q, "stuck", errors

        Jv = jacobian(q)[:3]   # only the position part
        dq = dls_step(Jv, e)

        # make the step smaller if it is too big
        if np.max(np.abs(dq)) > MAX_STEP:
            dq = dq * MAX_STEP / np.max(np.abs(dq))

        q = q + dq
        if use_limits:
            q = np.clip(q, low, high)

    # used all the iterations
    p = forward_kinematics(q)[:3, 3]
    errors.append(np.linalg.norm(target - p))
    return q, "max_iterations", errors


# ---------------------------------------------------------------------------
# Phase 3: position + tool axis IK
# The tool x-axis is the gripper direction (wrist_roll turns around it).
# For drawing we want it to point in a fixed direction, e.g. down [0, 0, -1].
# wrist_roll does not change this axis, so we keep wrist_roll fixed.
# ---------------------------------------------------------------------------
AXIS_TOLERANCE = np.deg2rad(0.5)   # rad
AXIS_WEIGHT = 0.05                 # m per rad, 1 deg of axis error ~ 0.9 mm
ARM_JOINTS = np.array([1, 1, 1, 1, 0], dtype=bool)   # joints the solver can move

# tool_axis : direction the gripper points to (tool x-axis, base frame)
def tool_axis(T):
    return T[:3, 0]

# axis_error : rotation vector that turns the tool axis a towards a_des
def axis_error(a, a_des):
    return np.cross(a, a_des)

# solve_ik_tool : like solve_ik, but can also ask for the tool axis
# axis = None -> only position, otherwise the unit vector the tool should point to
# returns q, status and the position error (m) of every iteration
def solve_ik_tool(target, q0, axis=None, active=ARM_JOINTS, max_iter=MAX_ITER):
    target = np.array(target, dtype=float)
    q = np.clip(np.array(q0, dtype=float), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    if axis is not None:
        axis = np.array(axis, dtype=float) / np.linalg.norm(axis)

    errors = []
    best = np.inf
    for i in range(max_iter):
        T = forward_kinematics(q)
        e_p = target - T[:3, 3]
        errors.append(np.linalg.norm(e_p))
        angle = 0.0
        if axis is not None:
            a = tool_axis(T)
            angle = np.arccos(np.clip(a @ axis, -1, 1))

        # check if we can stop
        if errors[i] < TOLERANCE and angle < AXIS_TOLERANCE:
            return q, "converged", errors
        cost = errors[i] + AXIS_WEIGHT * angle
        if i >= STUCK_ITER and best - cost < STUCK_TOL and i % STUCK_ITER == 0:
            return q, "stuck", errors
        if i % STUCK_ITER == 0:
            best = cost

        J = jacobian(q)
        if axis is None:
            Js = J[:3]
            e = e_p
        else:
            # only the part of omega that tilts the axis (not the roll around it)
            P = np.eye(3) - np.outer(a, a)
            Js = np.vstack([J[:3], AXIS_WEIGHT * P @ J[3:]])
            e = np.concatenate([e_p, AXIS_WEIGHT * axis_error(a, axis)])

        dq = np.zeros(5)
        dq[active] = dls_step(Js[:, active], e)

        # make the step smaller if it is too big
        if np.max(np.abs(dq)) > MAX_STEP:
            dq = dq * MAX_STEP / np.max(np.abs(dq))

        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])

    T = forward_kinematics(q)
    errors.append(np.linalg.norm(target - T[:3, 3]))
    return q, "max_iterations", errors
