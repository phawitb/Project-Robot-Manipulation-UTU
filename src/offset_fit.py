# Joint offset fit from table touches
# We move the arm by hand (torque off) so the gripper tip touches the table a few
# times. Every touch should have z = 0, so we look for the offsets of shoulder_lift,
# elbow_flex and wrist_flex that put all the touches on the table (Gauss-Newton).
# The point that touches the table is the lowest point of the fixed jaw, not the
# tool site, so we use the jaw mesh points.
import numpy as np
from forward_kinematics import forward_kinematics
from lerobot_arm import deg_to_model

FIT_JOINTS = [1, 2, 3]   # pan and wrist_roll do not change the tip height
RIDGE = 0.0005           # m per deg, keeps the offsets small (10 deg costs like 5 mm)
JAW_RADIUS = 0.025       # m, use jaw points closer than this to the tool site
JAW_MESH = "wrist_roll_follower_so101_v1"

jaw = None   # jaw points, loaded the first time we need them


# jaw_points : fixed jaw points near the tip in the tool frame (from the MuJoCo model)
def jaw_points():
    global jaw
    if jaw is not None:
        return jaw
    import mujoco
    from mujoco_arm import MujocoArm
    from robot_control import HOME
    arm = MujocoArm(HOME)
    m, d = arm.model, arm.data
    site = m.site("gripperframe").id
    R = d.site_xmat[site].reshape(3, 3)
    p = d.site_xpos[site]
    points = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = m.geom_dataid[g]
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mesh) != JAW_MESH:
            continue
        start = m.mesh_vertadr[mesh]
        n = m.mesh_vertnum[mesh]
        world = m.mesh_vert[start:start + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        points.append((world - p) @ R)   # world -> tool frame
    points = np.vstack(points)
    jaw = points[np.linalg.norm(points, axis=1) < JAW_RADIUS]
    return jaw


# tip_heights : height (m) of the lowest jaw point for every touch
def tip_heights(raw_deg, offset_deg):
    points = jaw_points()
    heights = []
    for r in raw_deg:
        T = forward_kinematics(deg_to_model(r, offset_deg))
        z = points @ T[:3, :3].T[:, 2] + T[2, 3]
        heights.append(np.min(z))
    return np.array(heights)


# fit_offsets : touches (raw LeRobot deg) -> new offsets (deg), heights before and after (m)
def fit_offsets(raw_deg, offset_deg, table_z=0.0, iterations=20):
    raw_deg = np.array(raw_deg, dtype=float)
    offset = np.array(offset_deg, dtype=float)
    before = tip_heights(raw_deg, offset) - table_z
    h = 1e-3   # deg, step for the numerical derivative
    for _ in range(iterations):
        r = tip_heights(raw_deg, offset) - table_z
        J = np.zeros((len(r), len(FIT_JOINTS)))
        for k, j in enumerate(FIT_JOINTS):
            moved = offset.copy()
            moved[j] += h
            J[:, k] = (tip_heights(raw_deg, moved) - table_z - r) / h
        # least squares with a small ridge term
        A = np.vstack([J, RIDGE * np.eye(len(FIT_JOINTS))])
        b = np.concatenate([-r, -RIDGE * offset[FIT_JOINTS]])
        dx = np.linalg.lstsq(A, b, rcond=None)[0]
        offset[FIT_JOINTS] += dx
        if np.max(np.abs(dx)) < 1e-4:
            break
    after = tip_heights(raw_deg, offset) - table_z
    return offset, before, after
