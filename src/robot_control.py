# Cartesian controller for the SO-101 (Phase 3)
# robot can be MujocoArm or LeRobotArm, both have dt, read_q() and command_q(q)
# steps: path every dt -> IK for every point -> check -> send to robot -> log
# we plan the whole task first, so the robot does not stop in the middle
import csv
import numpy as np
from forward_kinematics import forward_kinematics
from inverse_kinematics import JOINT_LIMITS, solve_ik, tool_axis
import trajectory
import shapes

HOME = np.deg2rad([0, -45, 45, 45, 0])   # safe start pose (same as Phase 2)
DOWN = np.array([0.0, 0.0, -1.0])        # tool pointing down at the table

# parameters
MAX_SPEED = 0.03          # m/s, peak tool speed on Cartesian paths
MAX_JOINT_SPEED = 0.6     # rad/s, peak joint speed on joint moves
MAX_JOINT_JUMP = 0.08     # rad, biggest joint change allowed between two samples
REACH_TOLERANCE = 0.003   # m, target counts as reached if closer than this
SETTLE_TIME = 1.0         # s, longest time we wait for the robot to settle
MIN_HEIGHT = -0.001       # m, lowest allowed z of the drawing point
LIMIT_MARGIN = 0.02       # rad, keep this far from the joint limits
JAW_TIP = 0.0064          # m, tip of the fixed jaw beyond the gripper site along the tool axis (mesh)


class PlanningError(Exception):
    pass


# Segment : one planned piece of motion (q for every control tick)
class Segment:
    def __init__(self, label, q, p_des):
        self.label = label
        self.q = np.array(q)          # n x 5
        self.p_des = np.array(p_des)  # n x 3, desired drawing point


class CartesianController:
    def __init__(self, robot, max_speed=MAX_SPEED, axis=None, pen_length=0.0,
                 reach_tolerance=REACH_TOLERANCE, min_height=MIN_HEIGHT, verbose=True):
        self.robot = robot
        self.dt = robot.dt
        self.max_speed = max_speed
        self.axis = None if axis is None else np.array(axis, dtype=float) / np.linalg.norm(axis)
        self.pen_length = pen_length
        self.reach_tolerance = reach_tolerance
        self.min_height = min_height
        self.verbose = verbose
        self.log = []      # one row per control tick
        self.time = 0.0
        self.segment = ""  # label of the segment that is running now

    def say(self, *args):
        if self.verbose:
            print(*args)

    # point : the drawing point for joint angles q (gripper site + pen, the pen only
    # counts while the tool axis is fixed)
    def point(self, q):
        T = forward_kinematics(q)
        if self.axis is None:
            return T[:3, 3]
        return T[:3, 3] + self.pen_length * tool_axis(T)

    def position(self):
        return self.point(self.robot.read_q())

    # ik : joint angles that put the drawing point at p, starting from q_seed
    def ik(self, p, q_seed):
        target = np.array(p, dtype=float)
        if target[2] < self.min_height:
            raise PlanningError(f"{np.round(target * 1000, 1)} mm is below z = {self.min_height * 1000:.0f} mm")
        if self.axis is not None:
            target = target - self.pen_length * self.axis   # gripper tip target
        # wrist_roll is not used (it does not move the tool point or the tool axis)
        q, status, errors = solve_ik(target, q_seed, axis=self.axis, use_roll=False)
        if status != "converged":
            raise PlanningError(f"IK failed for {np.round(np.array(p) * 1000, 1)} mm "
                                f"({status}, error {errors[-1] * 1000:.1f} mm)")
        low = JOINT_LIMITS[:, 0] + LIMIT_MARGIN
        high = JOINT_LIMITS[:, 1] - LIMIT_MARGIN
        if np.any(q < low) or np.any(q > high):
            raise PlanningError(f"{np.round(np.array(p) * 1000, 1)} mm is too close to a joint limit "
                                f"(q = {np.round(np.rad2deg(q), 1)} deg)")
        return q

    # plan_path : IK for every sample of a Cartesian path
    def plan_path(self, label, path, q_start):
        path = np.atleast_2d(path)
        if np.min(path[:, 2]) < self.min_height:
            raise PlanningError(f"{label}: path goes below z = {self.min_height * 1000:.0f} mm")
        q_traj = np.zeros((len(path), 5))
        q = np.array(q_start, dtype=float)
        for k, p in enumerate(path):
            q_new = self.ik(p, q)
            jump = np.max(np.abs(q_new - q))
            if k > 0 and jump > MAX_JOINT_JUMP:
                raise PlanningError(f"{label}: joint jump of {np.rad2deg(jump):.1f} deg at sample {k} "
                                    "(singularity or joint limit?)")
            q_traj[k] = q = q_new
        return Segment(label, q_traj, path)

    # plan_line : straight Cartesian line from the point of q_start to p_goal
    def plan_line(self, label, q_start, p_goal, smooth_from=None):
        p0 = self.point(q_start) if smooth_from is None else smooth_from
        _, path = trajectory.line(p0, p_goal, self.max_speed, self.dt)
        return self.plan_path(label, path, q_start)

    # plan_joint : joint space move q_start -> q_goal (used to get to the start of a task)
    # check_height=False only for moves from a known pose (the rest pose of the real robot)
    def plan_joint(self, label, q_start, q_goal, check_height=True):
        _, q = trajectory.joint_move(q_start, q_goal, MAX_JOINT_SPEED, self.dt)
        p = np.array([self.point(qk) for qk in q])
        if check_height and np.min(p[:, 2]) < self.min_height:
            raise PlanningError(f"{label}: joint move goes below z = {self.min_height * 1000:.0f} mm")
        return Segment(label, q, p)

    # execute : send planned segments to the robot and log everything
    def execute(self, segments):
        for seg in segments:
            self.say(f"  {seg.label:<24s} {len(seg.q) * self.dt:5.1f} s")
            self.segment = seg.label
            for q_cmd, p_des in zip(seg.q, seg.p_des):
                self.robot.command_q(q_cmd)
                self.time += self.dt
                q_meas = self.robot.read_q()
                self.log.append((self.time, seg.label, p_des, q_cmd, q_meas, self.point(q_meas)))
        self.segment = ""

    # wait_until_reached : keep the last command and check the error to the target
    def wait_until_reached(self, target, q_cmd):
        target = np.array(target, dtype=float)
        error = np.inf
        for _ in range(int(SETTLE_TIME / self.dt)):
            error = np.linalg.norm(self.position() - target)
            if error < self.reach_tolerance:
                break
            self.robot.command_q(q_cmd)
            self.time += self.dt
        reached = error < self.reach_tolerance
        self.say(f"  target {np.round(target * 1000, 1)} mm: "
                 f"{'reached' if reached else 'NOT reached'}, error {error * 1000:.2f} mm")
        return reached, error

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    # move_joints : go to joint angles q_goal (for example HOME)
    def move_joints(self, q_goal, label="joint move", check_height=True):
        seg = self.plan_joint(label, self.robot.read_q(), q_goal, check_height)
        self.execute([seg])
        return seg.q[-1]

    # move_to : go to a Cartesian target position [x, y, z] (m)
    # mode = "line" (straight tool path) or "joint" (joint interpolation)
    def move_to(self, target, mode="line"):
        q_now = self.robot.read_q()
        if mode == "line":
            seg = self.plan_line("move to", q_now, target)
        else:
            seg = self.plan_joint("move to", q_now, self.ik(target, q_now))
        self.execute([seg])
        return self.wait_until_reached(target, seg.q[-1])

    # follow_waypoints : P1 -> P2 -> ... -> PN with straight lines, stop at every point
    def follow_waypoints(self, waypoints):
        waypoints = np.array(waypoints, dtype=float)
        q = self.robot.read_q()
        q_first = self.ik(waypoints[0], q)
        segments = [self.plan_joint("to P1", q, q_first)]
        q = q_first
        for k in range(1, len(waypoints)):
            seg = self.plan_line(f"P{k} -> P{k + 1}", q, waypoints[k], smooth_from=waypoints[k - 1])
            segments.append(seg)
            q = seg.q[-1]
        self.say(f"planned {len(waypoints)} waypoints, {sum(len(s.q) for s in segments) * self.dt:.1f} s")
        results = []
        self.execute(segments[:1])
        results.append(self.wait_until_reached(waypoints[0], segments[0].q[-1]))
        for k, seg in enumerate(segments[1:], start=1):
            self.execute([seg])
            results.append(self.wait_until_reached(waypoints[k], seg.q[-1]))
        return results

    # plan_drawing : all segments for a list of strokes in a drawing plane
    # the pen is lifted by `lift` metres between strokes
    def plan_drawing(self, strokes, plane, lift=0.02):
        normal = shapes.plane_normal(plane)
        q = self.robot.read_q()
        segments = []
        for i, st in enumerate(strokes):
            pts = shapes.to_3d(st["points"], plane)
            above = pts[0] + lift * normal
            if i == 0:
                q_above = self.ik(above, q)
                segments.append(self.plan_joint("to start", q, q_above))
            else:
                segments.append(self.plan_line(f"travel to stroke {i + 1}", q, above))
            q = segments[-1].q[-1]
            segments.append(self.plan_line("pen down", q, pts[0], smooth_from=above))
            q = segments[-1].q[-1]
            _, path = trajectory.polyline(pts, self.max_speed, self.dt, smooth=st["smooth"])
            segments.append(self.plan_path(f"stroke {i + 1}", path, q))
            q = segments[-1].q[-1]
            segments.append(self.plan_line("pen up", q, pts[-1] + lift * normal, smooth_from=pts[-1]))
            q = segments[-1].q[-1]
        return segments

    # draw : plan, then execute a drawing; returns the planned segments
    def draw(self, strokes, plane, lift=0.02):
        segments = self.plan_drawing(strokes, plane, lift)
        total = sum(len(s.q) for s in segments) * self.dt
        self.say(f"planned {len(strokes)} strokes, {len(segments)} segments, {total:.1f} s")
        self.execute(segments)
        return segments

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def log_arrays(self):
        t = np.array([r[0] for r in self.log])
        labels = [r[1] for r in self.log]
        p_des = np.array([r[2] for r in self.log])
        q_cmd = np.array([r[3] for r in self.log])
        q_meas = np.array([r[4] for r in self.log])
        p_meas = np.array([r[5] for r in self.log])
        return t, labels, p_des, q_cmd, q_meas, p_meas

    def save_log(self, filename):
        with open(filename, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "segment", "x_des", "y_des", "z_des", "x", "y", "z"]
                       + [f"q{i + 1}_cmd" for i in range(5)] + [f"q{i + 1}" for i in range(5)])
            for t, label, p_des, q_cmd, q_meas, p_meas in self.log:
                w.writerow([f"{t:.3f}", label] + [f"{v:.6f}" for v in (*p_des, *p_meas, *q_cmd, *q_meas)])


# path_error : distance from every measured point to the closest point of the desired path
# (does not depend on timing, so it shows the shape accuracy)
def path_error(p_meas, p_des):
    a = p_des[:-1]
    b = p_des[1:]
    ab = b - a
    L2 = np.maximum(np.sum(ab**2, axis=1), 1e-16)
    errors = np.zeros(len(p_meas))
    for k, p in enumerate(p_meas):
        s = np.clip(np.sum((p - a) * ab, axis=1) / L2, 0, 1)
        errors[k] = np.min(np.linalg.norm(a + s[:, None] * ab - p, axis=1))
    return errors
