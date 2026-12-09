# Real SO-101 for the Cartesian controller (LeRobot SDK)
# LeRobot gives joint angles in degrees (use_degrees=True), 0 deg = middle of the
# calibrated range, same zero as so101_new_calib.xml that our FK uses.
#   q_model = SIGN * deg2rad(deg) + offset
import json
import time
from pathlib import Path
import numpy as np
from forward_kinematics import JOINT_NAMES
from inverse_kinematics import JOINT_LIMITS

JOINT_SIGN = np.array([1, 1, 1, 1, 1])
JOINT_OFFSET_DEG = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
LIMIT_MARGIN = np.deg2rad(1.0)    # stay this far inside the joint limits
OUTSIDE_LIMIT = np.deg2rad(5.0)   # error if a command is more than this outside
READ_RETRIES = 3                  # sometimes a motor misses a packet, so try again

# the arm hangs a bit lower than the command (gravity), so we slowly add the
# missing angle to the command (like an I controller)
COMP_TIME = 0.5       # s
COMP_MAX_DEG = 4.0    # max correction per joint

# joint offsets we measured with the table touch fit (one entry per calibration id)
OFFSETS_FILE = Path(__file__).resolve().parent.parent / "hardware" / "joint_offsets.json"


def load_offsets(robot_id):
    try:
        data = json.loads(OFFSETS_FILE.read_text())
        return np.array(data[robot_id], dtype=float)
    except (OSError, KeyError, ValueError):
        return JOINT_OFFSET_DEG.astype(float)


def save_offsets(robot_id, offset_deg):
    try:
        data = json.loads(OFFSETS_FILE.read_text())
    except (OSError, ValueError):
        data = {}
    data[robot_id] = [round(float(x), 3) for x in offset_deg]
    OFFSETS_FILE.write_text(json.dumps(data, indent=2) + "\n")


# calibration_ids : calibration files that LeRobot has on this computer
def calibration_ids():
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    except ImportError:
        return []
    ids = []
    for name in ["so_follower", "so101_follower"]:
        folder = HF_LEROBOT_CALIBRATION / "robots" / name
        if folder.is_dir():
            ids += [f.stem for f in folder.glob("*.json")]
    return sorted(set(ids))


def make_robot(port, robot_id, max_relative_deg):
    # the module name is different in older LeRobot versions
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    config = SO101FollowerConfig(port=port, id=robot_id, use_degrees=True,
                                 max_relative_target=max_relative_deg)
    return SO101Follower(config)


def deg_to_model(deg, offset_deg=JOINT_OFFSET_DEG):
    return JOINT_SIGN * np.deg2rad(deg) + np.deg2rad(offset_deg)


def model_to_deg(q, offset_deg=JOINT_OFFSET_DEG):
    return np.rad2deg((q - np.deg2rad(offset_deg)) * JOINT_SIGN)


class LeRobotArm:
    def __init__(self, port, robot_id, dt=0.02, max_relative_deg=5.0, gripper=None, compensate=True):
        self.robot = make_robot(port, robot_id, max_relative_deg)
        # without a calibration file LeRobot asks on the keyboard, so stop here instead
        if not self.robot.calibration:
            known = ", ".join(calibration_ids()) or "none"
            raise RuntimeError(f"no calibration file for id '{robot_id}' (known ids: {known}). "
                               "Calibrate first with lerobot-calibrate.")
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            self.robot.bus.write_calibration(self.robot.calibration)

        self.dt = dt
        self.robot_id = robot_id
        self.offset_deg = load_offsets(robot_id)
        positions = self.robot.bus.sync_read("Present_Position")
        self.rest_deg = np.array([positions[name] for name in JOINT_NAMES])
        self.meas_deg = self.rest_deg
        # keep the gripper where it is (it holds the pen)
        if gripper is None:
            self.gripper = positions["gripper"]
        else:
            self.gripper = gripper
        self.next_tick = time.perf_counter()
        self.compensate = compensate
        self.reset_compensation()

    # after a serial error the Feetech SDK can keep the "port in use" flag and then
    # everything fails, we only use the bus from one thread so we clear it each time
    def _free_port(self):
        self.robot.bus.port_handler.is_using = False

    def reset_compensation(self):
        self.bias_deg = np.zeros(5)
        self.cmd_deg = None

    # read_q : measured joint angles in rad
    def read_q(self):
        self._free_port()
        positions = self.robot.bus.sync_read("Present_Position", num_retry=READ_RETRIES)
        self.gripper_measured = positions["gripper"]   # 0..100, for the 3D view
        self.meas_deg = np.array([positions[name] for name in JOINT_NAMES])
        return deg_to_model(self.meas_deg, self.offset_deg)

    # bounds : joint limits, but also allow the rest pose and the current pose
    # (the folded rest pose is a bit outside the model limits)
    def bounds(self):
        rest = deg_to_model(self.rest_deg, self.offset_deg)
        here = deg_to_model(self.meas_deg, self.offset_deg)
        low = np.minimum(JOINT_LIMITS[:, 0] + LIMIT_MARGIN, np.minimum(rest, here) - LIMIT_MARGIN)
        high = np.maximum(JOINT_LIMITS[:, 1] - LIMIT_MARGIN, np.maximum(rest, here) + LIMIT_MARGIN)
        return low, high

    def outside_model_limits(self):
        q = deg_to_model(self.meas_deg, self.offset_deg)
        return bool(np.any(q < JOINT_LIMITS[:, 0]) or np.any(q > JOINT_LIMITS[:, 1]))

    # command_q : send joint angles (rad) and wait for the next control tick
    def command_q(self, q):
        q = np.array(q, dtype=float)
        low, high = self.bounds()
        if np.any(q < low - OUTSIDE_LIMIT) or np.any(q > high + OUTSIDE_LIMIT):
            raise ValueError(f"command outside the joint limits: {np.round(np.rad2deg(q), 1)} deg")
        deg = model_to_deg(np.clip(q, low, high), self.offset_deg)
        if self.compensate and self.cmd_deg is not None:
            error = self.cmd_deg - self.meas_deg
            self.bias_deg = self.bias_deg + self.dt / COMP_TIME * error
            self.bias_deg = np.clip(self.bias_deg, -COMP_MAX_DEG, COMP_MAX_DEG)
        self.cmd_deg = deg
        self._send(deg + self.bias_deg)

    def _send(self, deg):
        action = {}
        for i, name in enumerate(JOINT_NAMES):
            action[name + ".pos"] = float(deg[i])
        action["gripper.pos"] = float(self.gripper)
        # send_action also reads the position, and it has no retry
        for attempt in range(READ_RETRIES + 1):
            try:
                self._free_port()
                self.robot.send_action(action)
                break
            except ConnectionError:
                if attempt == READ_RETRIES:
                    raise
        # wait so the control rate stays at 1/dt
        self.next_tick = max(self.next_tick + self.dt, time.perf_counter())
        time.sleep(max(self.next_tick - time.perf_counter(), 0))

    # hold : stay where the arm is now
    def hold(self):
        self.reset_compensation()
        self._send(model_to_deg(self.read_q(), self.offset_deg))

    def torque_off(self):
        self._free_port()
        self.robot.bus.disable_torque()
        self.reset_compensation()

    def torque_on(self):
        self.hold()   # goal = present position, so the arm does not jump
        self._free_port()
        self.robot.bus.enable_torque()

    def close(self):
        # this switches the torque off, the arm should be resting first
        self._free_port()
        self.robot.disconnect()
