# MuJoCo version of the SO-101 for the Cartesian controller
# Same scene as in Phase 1 and 2, with our measured link offsets put into the model.
# The arm is moved by the position actuators of the model (like the real servos),
# so the measured joint angles lag a little behind the commanded ones.
import time
from pathlib import Path
import numpy as np
import mujoco
from forward_kinematics import JOINT_NAMES, MEASURED_OFFSETS_M

SCENE = Path(__file__).resolve().parents[1] / "assets" / "scene.xml"


class MujocoArm:
    # realtime=True waits so the simulation runs as fast as the real robot
    def __init__(self, q_start, dt=0.02, viewer=False, realtime=False):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        joint_ids = [self.model.joint(name).id for name in JOINT_NAMES]
        self.qpos_ids = self.model.jnt_qposadr[joint_ids]
        self.act_ids = [self.model.actuator(name).id for name in JOINT_NAMES]
        self.base = self.model.body("base").id
        self.tool = self.model.site("gripperframe").id

        # use our measured offsets in MuJoCo (like in Phase 1 and 2)
        body_ids = self.model.jnt_bodyid[joint_ids]
        self.model.body_pos[body_ids] = MEASURED_OFFSETS_M[:5]
        self.model.site_pos[self.tool] = MEASURED_OFFSETS_M[5]

        self.data = mujoco.MjData(self.model)
        self.data.qpos[self.qpos_ids] = q_start
        self.data.ctrl[self.act_ids] = q_start
        mujoco.mj_forward(self.model, self.data)

        self.dt = dt
        self.substeps = round(dt / self.model.opt.timestep)
        self.realtime = realtime or viewer
        self.viewer = None
        if viewer:
            from mujoco import viewer as mj_viewer   # on macOS this needs: mjpython
            self.viewer = mj_viewer.launch_passive(self.model, self.data)

    def read_q(self):
        return self.data.qpos[self.qpos_ids].copy()

    # tool_position : MuJoCo's own tool position in the base frame (independent of our FK)
    def tool_position(self):
        R = self.data.xmat[self.base].reshape(3, 3)
        return R.T @ (self.data.site_xpos[self.tool] - self.data.xpos[self.base])

    def command_q(self, q):
        start = time.perf_counter()
        self.data.ctrl[self.act_ids] = q
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()
        if self.realtime:
            time.sleep(max(self.dt - (time.perf_counter() - start), 0))

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
