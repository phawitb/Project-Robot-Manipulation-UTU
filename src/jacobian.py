# Geometric Jacobian of the SO-101 (DH model from Phase 1)
import numpy as np
from forward_kinematics import dh_frames, DH5_TO_TOOL

# jacobian : 6x5 Jacobian, rows = [vx, vy, vz, wx, wy, wz]
def jacobian(q):
    frames = dh_frames(q)   # frames 0..5 from Phase 1
    p_tool = (frames[5] @ DH5_TO_TOOL)[:3, 3]
    J = np.zeros((6, 5))
    for i in range(5):
        z = frames[i][:3, 2]   # axis of joint i+1
        o = frames[i][:3, 3]   # a point on that axis
        J[:3, i] = np.cross(z, p_tool - o)
        J[3:, i] = z
    return J
