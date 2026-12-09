# forward_kinematics.py

import numpy as np
# Joint names
JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll"
]

# Measured offsets [m]
MEASURED_OFFSETS_M = np.array([
    [ 0.039,  0.000,  0.062],
    [-0.030, -0.018, -0.054],
    [-0.113, -0.028,  0.000],
    [-0.135,  0.005,  0.000],
    [ 0.000, -0.061,  0.018],
    [-0.008,  0.000, -0.098]
])

# Separate offsets
b = MEASURED_OFFSETS_M[0]
s = MEASURED_OFFSETS_M[1]
u = MEASURED_OFFSETS_M[2]
f = MEASURED_OFFSETS_M[3]
w = MEASURED_OFFSETS_M[4]
tool = MEASURED_OFFSETS_M[5]

# Calculate angles
beta2 = np.arctan2(u[0], -u[1])
beta3 = np.arctan2(-f[1], -f[0])

# DH Parameters
DH_A = np.array([
    -s[0],
    np.sqrt(u[0]**2 + u[1]**2),
    np.sqrt(f[0]**2 + f[1]**2),
    0,
    0
])

DH_D = np.array([
    s[2],
    0,
    0,
    s[1] + w[2],
    w[1]
])

DH_ALPHA = np.array([
    np.pi/2,
    0,
    0,
    np.pi/2,
    0
])

DH_THETA_OFFSET = np.array([
    0,
    beta2,
    beta3 - beta2,
    -np.pi/2 - beta3,
    0
])

# Base to DH0 transformation
BASE_TO_DH0 = np.eye(4)
BASE_TO_DH0[:3, :3] = np.diag([1, -1, -1])
BASE_TO_DH0[:3, 3] = b

# Tool rotation
c = 0.9988153863756341
s_alignment = 0.0486602911961388

R_DH5_GRIPPER = np.array([
    [c, s_alignment, 0],
    [-s_alignment, c, 0],
    [0, 0, 1]
])

R_GRIPPER_TOOL = np.array([
    [0, 0, 1],
    [0, 1, 0],
    [-1, 0, 0]
])

# DH5 to Tool transformation
DH5_TO_TOOL = np.eye(4)
DH5_TO_TOOL[:3, :3] = R_DH5_GRIPPER @ R_GRIPPER_TOOL
DH5_TO_TOOL[:3, 3] = R_DH5_GRIPPER @ tool


# Create DH transformation matrix
def dh_matrix(theta, d, a, alpha):
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    T = np.array([
        [ct, -st*ca, st*sa, a*ct],
        [st, ct*ca, -ct*sa, a*st],
        [0, sa, ca, d],
        [0, 0, 0, 1]
    ])

    return T


# Calculate all coordinate frames
def dh_frames(q):
    frames = []
    T = BASE_TO_DH0.copy()
    frames.append(T)

    for i in range(5):
        theta = q[i] + DH_THETA_OFFSET[i]
        T = T @ dh_matrix(
            theta,
            DH_D[i],
            DH_A[i],
            DH_ALPHA[i]
        )
        frames.append(T)

    return np.array(frames)


# Forward Kinematics
def forward_kinematics(q):
    frames = dh_frames(q)
    T = frames[5] @ DH5_TO_TOOL

    return T
