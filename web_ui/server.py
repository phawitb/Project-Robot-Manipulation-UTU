# Web UI for the SO-101 Cartesian controller (MuJoCo simulation and real robot)
#
#   python web_ui/server.py                 # then open http://127.0.0.1:8000
#   python web_ui/server.py --port 8080
#
# The browser only sends commands; everything runs here with the same code as the
# demos (robot_control.py). Threads:
#   main thread    renders the 3D view with MuJoCo (OpenGL wants the main thread on macOS)
#   http thread    answers the browser (JSON API + static files)
#   job thread     one robot motion at a time (task, jog, home, ...)
# A motion is always planned completely before the robot moves. A task runs on the real
# robot only after the user ran it in simulation with the same settings.
# STOP (button, Space or Esc) holds the arm where it is.
import argparse
import glob
import io
import json
import re
import shutil
import sys
import termios
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import mujoco
from PIL import Image
import shapes
from analysis import plot_task, summary_row
from forward_kinematics import JOINT_NAMES
from inverse_kinematics import JOINT_LIMITS
from mujoco_arm import MujocoArm
from robot_control import DOWN, HOME, JAW_TIP, CartesianController, PlanningError

FIGURES = ROOT / "results" / "figures"
DATA = ROOT / "results" / "data"
HISTORY = ROOT / "results" / "history"   # one folder per task run: run.json, figure, csv, video
RUN_ID = re.compile(r"^[A-Za-z0-9_-]+$")
VIDEO_TYPES = {"webm": "video/webm", "mp4": "video/mp4"}
SIM_REACH_TOLERANCE = 0.003   # m
SKETCH_AREA = [80, 60]         # mm, free hand drawings stay within +-80 (left/right) and +-60 (front/back)
HW_REACH_TOLERANCE = 0.010    # m
FRAME_SIZE = (720, 960)       # height, width of the 3D view


class Stopped(Exception):
    pass


class UserError(Exception):
    pass


# ----------------------------------------------------------------------
# Tasks (same as simulation/mujoco_demo.py and hardware/lerobot_demo.py)
# ----------------------------------------------------------------------

# task_spec : task settings from the browser form (mm -> m)
def task_spec(d):
    task = d.get("task", "square")
    if task == "text":
        word = str(d.get("word") or "").strip().upper()
        if not word:
            raise UserError("type a word to write")
        task = "text:" + word
    elif task != "sketch" and task not in shapes.SHAPES:
        raise UserError(f"unknown task {task}")
    # shapes are drawn on the table with the tool pointing down and the pen tip on the table (z = 0)
    plane = dict(shapes.PLANES["table"])
    plane["origin"] = np.array(plane["origin"], dtype=float) * [1, 1, 0]
    return {
        "task": task,
        "plane_name": "table",
        "plane": plane,
        "use_axis": True,
        "size": None,
        "sketch": sketch_of(d) if task == "sketch" else None,
        "speed": float(d.get("speed", 20)) / 1000,
        # z = 0 means the pen tip touches the table
        "pen_length": JAW_TIP + float(d.get("pen_length") or 0) / 1000,
        "lift": lift_of(d),
    }


# sketch_of : lines drawn by the user in the Drawing card, (u, v) in mm on the table plane
def sketch_of(d):
    lines = d.get("strokes") or []
    if not lines:
        raise UserError("draw something in the Drawing card first")
    if len(lines) > 40 or sum(len(line) for line in lines) > 4000:
        raise UserError("the drawing is too long, clear it and draw less")
    out = []
    for line in lines:
        pts = np.array(line, dtype=float).reshape(-1, 2)
        if np.any(np.abs(pts) > np.array(SKETCH_AREA) + 0.5):
            raise UserError("the drawing must stay inside the dashed area")
        if len(pts) >= 2:
            out.append(np.round(pts, 1))
    if not out:
        raise UserError("draw lines, not only dots")
    return out


# spec_key : the same task with the same settings has the same key (a task must pass in simulation
# before the robot may run it, and any change of the settings needs a new simulation run)
def spec_key(spec):
    sketch = None if spec["sketch"] is None else [line.tolist() for line in spec["sketch"]]
    return json.dumps([spec["task"], spec["plane_name"], np.round(spec["plane"]["origin"] * 1000, 1).tolist(),
                       spec["use_axis"], spec["size"], round(spec["speed"], 5), round(spec["pen_length"], 5),
                       round(spec["lift"], 5), sketch])


def lift_of(d):
    lift = d.get("lift")
    lift = 20.0 if lift in (None, "") else float(lift)
    if not 2 <= lift <= 80:
        raise UserError("pen lift must be 2-80 mm")
    return lift / 1000


def make_ctrl(arm, spec, real):
    return CartesianController(arm, max_speed=spec["speed"], axis=DOWN if spec["use_axis"] else None,
                               pen_length=spec["pen_length"],
                               reach_tolerance=HW_REACH_TOLERANCE if real else SIM_REACH_TOLERANCE,
                               verbose=False)


def strokes_of(spec):
    if spec["task"] == "sketch":   # free hand lines are smooth curves through the drawn points
        return [shapes.stroke(line / 1000, smooth=True) for line in spec["sketch"]]
    try:
        return shapes.make_shape(spec["task"], spec["size"])
    except ValueError as e:
        raise UserError(str(e))


# run_task : HOME -> task -> HOME
def run_task(ctrl, spec):
    ctrl.move_joints(HOME, "to HOME", check_height=False)
    ctrl.draw(strokes_of(spec), spec["plane"], spec["lift"])
    ctrl.move_joints(HOME, "to HOME")


# plan_task : plan HOME -> task -> HOME on a fresh MuJoCo arm, nothing moves
def plan_task(spec):
    arm = MujocoArm(HOME)
    ctrl = make_ctrl(arm, spec, real=False)
    strokes = strokes_of(spec)
    segments = ctrl.plan_drawing(strokes, spec["plane"], spec["lift"])
    paths = [shapes.to_3d(s["points"], spec["plane"]) for s in strokes]
    segments.append(ctrl.plan_joint("to HOME", segments[-1].q[-1], HOME))
    plane = spec["plane"]
    return {
        "task": spec["task"],
        "time": round(sum(len(s.q) for s in segments) * ctrl.dt, 1),
        "paths": [np.round(np.array(p) * 1000, 2).tolist() for p in paths],
        "view": {k: np.round(np.array(plane[k], dtype=float) * (1000 if k == "origin" else 1), 3).tolist()
                 for k in ("origin", "u", "v")},
    }


def serial_ports():
    ports = []
    for pattern in ("/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        ports += glob.glob(pattern)
    return sorted(ports)


# ----------------------------------------------------------------------
# Session: the connected robot and the job that is running on it
# ----------------------------------------------------------------------

# usb_lost : True for errors of a serial port that is gone (not for a missed motor packet)
def usb_lost(e):
    return isinstance(e, (OSError, termios.error)) and not isinstance(e, ConnectionError)


class Session:
    def __init__(self):
        self.lock = threading.Lock()   # session state
        self.bus = threading.RLock()   # robot access (serial bus is not thread safe)
        self.stop = threading.Event()
        self.arm = None                # real robot (None = not connected)
        self.sim = None                # MuJoCo arm while a simulation runs
        self.lost_rest = None          # (id, rest pose) of a robot whose USB connection was lost
        self.ctrl = None               # controller for jog / goto / home
        self.job = None                # name of the running job
        self.torque = True
        self.q_rest = None
        self.last_q = None
        self.messages = []
        self.trail = []                # drawn points (mm), None = pen lifted
        self.trail_id = 0
        self.pen_ctrl = None           # controller whose pen draws the trail
        self.plan = None
        self.plan_id = 0
        self.progress = None           # (controller, total time)
        self.results = load_history()   # newest first
        self.results_ver = 0
        self.run_id = None             # history folder of the task that is running
        self.sim_ok = set()            # spec_key of the tasks that passed in simulation
        self.camera = {"azimuth": 200.0, "elevation": -35.0, "distance": 0.65, "lookat": [0.18, 0.0, 0.06]}
        self.frame = b""
        self.frame_wanted = 0.0

    # -- messages ------------------------------------------------------

    def msg(self, text, level="info"):
        with self.lock:
            self.messages.append({"id": len(self.messages) + 1, "t": time.strftime("%H:%M:%S"),
                                  "level": level, "text": str(text)})
        print(f"[{level}] {text}")

    def say(self, *args):
        self.msg(" ".join(" ".join(str(a) for a in args).split()))

    # -- connection ----------------------------------------------------

    def connect(self, d):
        if self.arm is not None:
            raise UserError("already connected, disconnect first")
        port = d.get("port")
        if not port:
            raise UserError("choose the serial port of the arm")
        try:
            from lerobot_arm import LeRobotArm
        except ImportError as e:
            raise UserError(f"LeRobot is not installed in this Python: {e}")
        self.msg(f"connecting to {port} (id {d.get('id')}) ...")
        try:
            arm = LeRobotArm(port, d.get("id") or "my_awesome_follower_arm")
        except Exception as e:
            raise UserError(f"could not connect: {e}")

        self._wrap(arm)
        self.arm, self.torque = arm, True
        self.last_q = self.q_rest = arm.read_q()
        if self.lost_rest is not None and self.lost_rest[0] == arm.robot_id:
            # connected again after the USB was lost: the arm is not at rest now, keep the old rest pose
            from lerobot_arm import model_to_deg
            self.q_rest = self.lost_rest[1]
            arm.rest_deg = model_to_deg(self.q_rest, arm.offset_deg)
            self.msg("rest pose kept from before the USB connection was lost")
        self.lost_rest = None
        self.touches = []
        if np.any(arm.offset_deg):
            self.msg(f"joint offsets {np.round(arm.offset_deg, 2)} deg (from hardware/joint_offsets.json)")
        self.msg(f"connected, rest pose {np.round(np.rad2deg(self.q_rest), 1)} deg. Press HOME to start.")
        self.ctrl = CartesianController(arm, max_speed=0.02, verbose=True, pen_length=JAW_TIP,
                                        reach_tolerance=HW_REACH_TOLERANCE)
        self.ctrl.say = self.say
        self.clear_trail()

    # _wrap : every command checks STOP, every reading is cached and adds to the pen trail
    def _wrap(self, arm, robot=True):
        command_q, read_q = arm.command_q, arm.read_q

        def checked_command(q):
            if self.stop.is_set():
                raise Stopped()
            with self.bus:
                command_q(q)

        def cached_read():
            with self.bus:
                q = read_q()
            if robot:
                self.last_q = q
            pen = self.pen_ctrl
            if pen is not None:
                down = pen.segment.startswith("stroke") or "->" in pen.segment
                with self.lock:
                    if down:
                        self.trail.append(np.round(pen.point(q) * 1000, 2).tolist())
                    elif self.trail and self.trail[-1] is not None:
                        self.trail.append(None)
            return q

        arm.command_q, arm.read_q = checked_command, cached_read

    def disconnect(self):
        if self.arm is None:
            return
        if not self.torque:
            raise UserError("turn the torque on first (the arm must be at rest before disconnecting)")

        def go_rest_and_close():
            self.to_rest()
            self._close()
        self.start("disconnect", go_rest_and_close)

    def _close(self):
        arm, self.arm, self.ctrl = self.arm, None, None
        try:
            arm.close()
        finally:
            self.msg("disconnected (torque off)")

    # -- jobs ----------------------------------------------------------

    # start : run fn in the job thread (robot=False for a simulation, it does not need the robot)
    def start(self, name, fn, robot=True):
        with self.lock:
            if robot and self.arm is None:
                raise UserError("connect the robot first")
            if self.job:
                raise UserError(f"busy ({self.job}), press STOP first")
            if robot and not self.torque:
                raise UserError("torque is off, turn it on first")
            self.job = name
            self.stop.clear()
        threading.Thread(target=self._run, args=(name, fn), daemon=True).start()

    def _run(self, name, fn):
        try:
            fn()
        except Stopped:
            self.msg("STOPPED, the arm holds its position", "warn")
            self.hold()
        except PlanningError as e:
            self.msg(f"cannot do that: {e}", "error")
            self.hold()
        except Exception as e:
            traceback.print_exc()
            if usb_lost(e):
                self.lost(e)
            else:
                self.msg(f"{type(e).__name__}: {e}", "error")
                self.hold()
        finally:
            for c in (self.ctrl, self.pen_ctrl):
                if c is not None:
                    c.segment = ""
            with self.lock:
                self.job, self.pen_ctrl, self.progress, self.sim = None, None, None, None
            self.stop.clear()

    def hold(self):
        self.stop.clear()
        if self.arm is not None and self.sim is None:
            try:
                with self.bus:
                    self.arm.hold()
            except Exception as e:
                if usb_lost(e):
                    self.lost(e)
                else:
                    self.msg(f"hold failed: {e}", "error")

    # lost : the USB serial port is gone (cable, power, sleep). Forget the robot without moving it,
    # so the user can connect again. The motors keep holding their last position.
    def lost(self, e):
        arm = self.arm
        if arm is None:
            return
        self.arm, self.ctrl = None, None
        self.lost_rest = (arm.robot_id, self.q_rest)
        try:
            arm.robot.bus.port_handler.closePort()
        except Exception:
            pass
        self.msg(f"USB connection to the robot lost ({e}). The motors hold their last position. "
                 "Check the cable and the power, then press Connect again.", "error")

    def request_stop(self):
        if self.job:
            self.stop.set()
            self.msg("STOP requested", "warn")

    # -- commands ------------------------------------------------------

    def run(self, d):
        spec = task_spec(d)
        if spec_key(spec) not in self.sim_ok:
            raise UserError("simulate this task first (button 'Simulate'), the robot only runs "
                            "a task that passed in simulation with the same settings")
        plan = self.set_plan(plan_task(spec))
        name = spec["task"].replace(":", "_")
        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_real_{name}"

        def job():
            total = plan["time"] + 3.0
            ctrl = make_ctrl(self.arm, spec, real=True)
            ctrl.verbose = True
            ctrl.say = self.say
            self.clear_trail()
            with self.lock:
                self.pen_ctrl, self.progress = ctrl, (ctrl, total)
            self.msg(f"task {spec['task']} on the robot")
            status = "stopped"
            self.run_id = run_id   # the browser records the camera while this is set
            try:
                run_task(ctrl, spec)
                status = "done"
                self.msg(f"task {spec['task']} done in {ctrl.time:.1f} s", "ok")
            finally:
                try:
                    if ctrl.log:
                        self.save_results(spec, ctrl, f"web_real_{name}", status, run_id, "real")
                finally:
                    self.run_id = None
        self.start(f"task {spec['task']}", job)

    # simulate : run the task in MuJoCo (shown in the 3D view, the robot does not move).
    # The user does this before the robot may run the task.
    def simulate(self, d):
        spec = task_spec(d)
        plan = self.set_plan(plan_task(spec))
        name = spec["task"].replace(":", "_")
        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_sim_{name}"

        def job():
            sim = MujocoArm(HOME, realtime=True)
            self._wrap(sim, robot=False)
            ctrl = make_ctrl(sim, spec, real=False)
            ctrl.verbose = True
            ctrl.say = self.say
            self.clear_trail()
            with self.lock:
                self.sim, self.pen_ctrl, self.progress = sim, ctrl, (ctrl, plan["time"] + 3.0)
            self.msg(f"simulation of {spec['task']} (the robot does not move)")
            status = "stopped"
            try:
                run_task(ctrl, spec)
                status = "done"
            finally:
                if ctrl.log:
                    self.save_results(spec, ctrl, f"web_sim_{name}", status, run_id, "sim")
            self.sim_ok.add(spec_key(spec))
            self.msg(f"simulation ok ({ctrl.time:.1f} s), it can run on the robot now", "ok")
        self.start(f"simulation of {spec['task']}", job, robot=False)

    def save_results(self, spec, ctrl, name, status, run_id, mode):
        DATA.mkdir(parents=True, exist_ok=True)
        FIGURES.mkdir(parents=True, exist_ok=True)
        ctrl.save_log(DATA / f"{name}.csv")
        plot_task(spec["task"], ctrl, spec["plane"], FIGURES / f"{name}.png")
        row = summary_row(spec["task"], ctrl)
        # the latest run keeps the fixed names above (for the report), the history keeps every run
        folder = HISTORY / run_id
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / f"{name}.csv", folder / "log.csv")
        shutil.copy(FIGURES / f"{name}.png", folder / "figure.png")
        row.update(run=run_id, mode=mode, status=status,
                   date=time.strftime("%Y-%m-%d"), time=time.strftime("%H:%M:%S"),
                   figure=f"/results/history/{run_id}/figure.png", csv=f"/results/history/{run_id}/log.csv",
                   video=None, settings={"pen_mm": round((spec["pen_length"] - JAW_TIP) * 1000, 1),
                                         "lift_mm": round(spec["lift"] * 1000, 1),
                                         "speed_mm_s": round(spec["speed"] * 1000, 1)})
        (folder / "run.json").write_text(json.dumps(row, indent=2, default=float))
        with self.lock:
            self.results.insert(0, row)
            self.results_ver += 1
        note = "" if status == "done" else f" ({status}, only the part that was drawn)"
        self.msg(f"path error rms {row['path_rms_mm']} mm, max {row['path_max_mm']} mm{note} "
                 f"(saved results/figures/{name}.png)", "ok" if status == "done" else "warn")

    def preview(self, d):
        spec = task_spec(d)
        plan = plan_task(spec)
        plan["key"] = spec_key(spec)
        if self.job:   # keep showing the plan of the running task
            return plan
        self.set_plan(plan)
        self.msg(f"plan ok: {plan['task']}, about {plan['time']} s", "ok")
        return plan

    def set_plan(self, plan):
        with self.lock:
            self.plan_id += 1
            plan["id"] = self.plan_id
            self.plan = plan
        return plan

    def move(self, d):
        kind = d.get("kind", "goto")
        try:
            v = np.array([float(x) for x in d.get("xyz", [])[:3]]) / 1000
        except (TypeError, ValueError):
            raise UserError("give three numbers in mm")
        if len(v) != 3:
            raise UserError("give three numbers in mm")

        def job():
            target = self.ctrl.position() + v if kind == "jog" else v
            self.ctrl.move_to(target, mode="joint" if kind == "joint" else "line")
        self.start(kind, job)

    def home(self):
        self.start("home", lambda: self.ctrl.move_joints(HOME, "to HOME", check_height=False))

    def rest(self):
        self.start("rest", self.to_rest)

    # to_rest : the rest pose is on the mechanical stop, so no sag compensation there
    # (it would keep pushing the arm into the stop)
    def to_rest(self):
        arm = self.arm
        compensate = getattr(arm, "compensate", False)
        if compensate:
            arm.compensate = False
            arm.reset_compensation()
        try:
            self.ctrl.move_joints(self.q_rest, "to rest", check_height=False)
        finally:
            if compensate:
                arm.reset_compensation()
                arm.compensate = True

    def set_down(self, on):
        if self.ctrl is None:
            raise UserError("not connected")
        if not on:
            self.ctrl.axis = None
            self.msg("tool orientation free")
            return

        def job():
            self.ctrl.axis = DOWN
            try:
                self.ctrl.move_to(self.ctrl.position(), mode="joint")
                self.msg("tool points down", "ok")
            except Exception:
                self.ctrl.axis = None
                raise
        self.start("tool down", job)

    def settings(self, d):
        if "speed" in d and self.ctrl is not None:
            self.ctrl.max_speed = float(d["speed"]) / 1000

    def set_torque(self, on):
        if self.arm is None:
            raise UserError("connect the robot first")
        if self.job:
            raise UserError("robot is busy")
        with self.bus:
            if on:
                self.arm.torque_on()
            else:
                self.arm.torque_off()
        self.torque = bool(on)
        if on and self.arm.outside_model_limits():
            # folded by hand beyond the model limits: this is where the arm rests
            self.q_rest = self.last_q = self.arm.read_q()
            self.arm.rest_deg = self.arm.meas_deg.copy()
            self.msg(f"new rest pose {np.round(np.rad2deg(self.q_rest), 1)} deg (arm folded)")
        self.msg("torque ON, arm holds its position" if on else
                 "torque OFF: support the arm! Move it by hand and compare the joint angles / FK", "warn")

    # touch : table-touch calibration of the joint offsets (real robot)
    def touch(self, d):
        if self.arm is None:
            raise UserError("connect the robot first")
        if self.job:
            raise UserError("robot is busy")
        from lerobot_arm import model_to_deg, save_offsets
        from offset_fit import fit_offsets, tip_heights
        arm = self.arm
        old_offset = arm.offset_deg.copy()
        action = d.get("action")
        if action == "add":
            with self.bus:
                q = arm.read_q()
            self.touches.append(model_to_deg(q, arm.offset_deg))
            z = tip_heights(self.touches[-1:], arm.offset_deg)[0] * 1000
            self.msg(f"touch {len(self.touches)}: jaw tip z = {z:.1f} mm with the current offsets")
        elif action == "clear":
            self.touches = []
            self.msg("touches cleared")
        elif action == "fit":
            if len(self.touches) < 6:
                raise UserError("add at least 6 touches (different places and gripper tilts)")
            offset, before, after = fit_offsets(self.touches, arm.offset_deg)
            arm.offset_deg = offset
            save_offsets(arm.robot_id, offset)
            rms = lambda e: np.sqrt(np.mean(e ** 2)) * 1000
            self.msg(f"offsets {np.round(offset, 2)} deg saved for {arm.robot_id}. "
                     f"Tip height on the table: rms {rms(before):.1f} -> {rms(after):.1f} mm, "
                     f"max {np.abs(after).max() * 1000:.1f} mm", "ok")
            self.touches = []
        elif action == "pan_zero":
            # the arm points straight forward (+x) now, so this reading is pan = 0
            from lerobot_arm import JOINT_SIGN
            with self.bus:
                q = arm.read_q()
            raw = model_to_deg(q, arm.offset_deg)
            arm.offset_deg[0] = -JOINT_SIGN[0] * raw[0]
            save_offsets(arm.robot_id, arm.offset_deg)
            self.msg(f"pan offset {arm.offset_deg[0]:.2f} deg saved for {arm.robot_id} (forward = 0 deg)", "ok")
        elif action == "reset":
            arm.offset_deg = np.zeros(5)
            save_offsets(arm.robot_id, arm.offset_deg)
            self.msg(f"offsets reset to 0 for {arm.robot_id}", "warn")
        else:
            raise UserError(f"unknown touch action {action}")
        # the rest pose was measured with the old offsets, keep it at the same real pose
        self.q_rest = self.q_rest + np.deg2rad(arm.offset_deg - old_offset)
        return {"touches": len(self.touches)}

    def clear_trail(self):
        with self.lock:
            self.trail = []
            self.trail_id += 1

    # -- state for the browser -----------------------------------------

    def current_q(self):
        sim = self.sim
        if sim is not None:
            return sim.data.qpos[sim.qpos_ids].copy()
        if self.arm is None:
            return None
        if self.job:
            return self.last_q
        if self.bus.acquire(timeout=0.05):   # idle real robot: read the bus
            try:
                return self.arm.read_q()
            except Exception as e:
                if usb_lost(e):
                    self.lost(e)
                return self.last_q
            finally:
                self.bus.release()
        return self.last_q

    def state(self, query):
        msg_since = int(query.get("msg", 0))
        trail_since = int(query.get("trail", 0))
        trail_id = int(query.get("trail_id", -1))
        plan_id = int(query.get("plan", -1))
        q = self.current_q()
        out = {
            "connected": self.arm is not None, "simulating": self.sim is not None,
            "job": self.job, "torque": self.torque,
            "joint_names": JOINT_NAMES, "limits_deg": np.round(np.rad2deg(JOINT_LIMITS), 1).tolist(),
            "q_deg": None if q is None else np.round(np.rad2deg(q), 2).tolist(),
            "tool_mm": None, "down": False,
            "touches": len(getattr(self, "touches", [])),
            "offsets_deg": None if self.arm is None else np.round(self.arm.offset_deg, 2).tolist(),
            "segment": "", "progress": None,
        }
        ctrl = self.pen_ctrl or self.ctrl
        if q is not None and ctrl is not None:
            out["tool_mm"] = np.round(ctrl.point(q) * 1000, 1).tolist()
        if self.ctrl is not None:
            out["down"] = self.ctrl.axis is not None
        with self.lock:
            prog = self.progress
            if prog is not None:
                c, total = prog
                out["progress"] = min(c.time / max(total, 1e-6), 1.0)
                out["segment"] = c.segment
            elif self.ctrl is not None:
                out["segment"] = self.ctrl.segment
            out["messages"] = self.messages[msg_since:]
            if trail_id != self.trail_id:
                trail_since = 0
            out["trail_id"] = self.trail_id
            out["trail_from"] = trail_since
            out["trail"] = self.trail[trail_since:]
            out["plan_id"] = self.plan_id
            if plan_id != self.plan_id:
                out["plan"] = self.plan
            out["run_id"] = self.run_id
            out["sim_ok"] = sorted(self.sim_ok)
            out["results_ver"] = self.results_ver
            if int(query.get("results", -1)) != self.results_ver:
                out["results"] = self.results
        return out

    # save_video : camera recording of a task run, uploaded by the browser after the run
    def save_video(self, run_id, ext, data):
        if not RUN_ID.match(run_id or "") or ext not in VIDEO_TYPES:
            raise UserError("bad video name")
        folder = HISTORY / run_id
        if not (folder / "run.json").is_file():
            raise UserError("no such run (nothing was drawn)")
        (folder / f"video.{ext}").write_bytes(data)
        video = f"/results/history/{run_id}/video.{ext}"
        with self.lock:
            for row in self.results:
                if row.get("run") == run_id:
                    row["video"] = video
                    (folder / "run.json").write_text(json.dumps(row, indent=2, default=float))
            self.results_ver += 1
        self.msg(f"camera video saved ({len(data) / 1e6:.1f} MB, results/history/{run_id}/)", "ok")

    def delete_run(self, run_id):
        if not RUN_ID.match(run_id or "") or not (HISTORY / run_id).is_dir():
            raise UserError("no such run")
        shutil.rmtree(HISTORY / run_id)
        with self.lock:
            self.results = [r for r in self.results if r.get("run") != run_id]
            self.results_ver += 1

    def shutdown(self):
        self.request_stop()
        for _ in range(100):
            if not self.job:
                break
            time.sleep(0.05)
        if self.arm is not None and self.torque:
            print("going back to the rest pose ...")
            try:
                self.to_rest()
            except Exception as e:
                print("could not go to rest:", e)
        if self.arm is not None:
            self._close()


# ----------------------------------------------------------------------
# 3D view (MuJoCo off-screen rendering, main thread)
# ----------------------------------------------------------------------

def add_line(scene, points, rgba, width):
    for a, b in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.array(a, float), np.array(b, float))
        scene.ngeom += 1


def runs(trail):
    run = []
    for p in trail:
        if p is None:
            if len(run) > 1:
                yield run
            run = []
        else:
            run.append(p)
    if len(run) > 1:
        yield run


# base_to_world : the robot base is not at the world origin in scene.xml
def base_to_world(twin, points_mm):
    R = twin.data.xmat[twin.base].reshape(3, 3)
    return (np.array(points_mm, dtype=float) / 1000) @ R.T + twin.data.xpos[twin.base]


def render_loop(session):
    twin = MujocoArm(HOME)
    twin.model.vis.global_.offheight, twin.model.vis.global_.offwidth = FRAME_SIZE
    renderer = mujoco.Renderer(twin.model, *FRAME_SIZE, max_geom=12000)
    gripper_joint = twin.model.joint("gripper").id
    gripper_qpos = twin.model.jnt_qposadr[gripper_joint]
    cam = mujoco.MjvCamera()
    green = np.array([0.1, 0.75, 0.3, 0.55], dtype=np.float32)
    red = np.array([0.9, 0.1, 0.1, 1.0], dtype=np.float32)
    while True:
        start = time.perf_counter()
        if time.time() - session.frame_wanted > 3:   # nobody is watching
            time.sleep(0.2)
            continue
        arm, sim = session.arm, session.sim
        if sim is not None:
            twin.data.qpos[:] = sim.data.qpos
        else:
            q = session.current_q() if arm is not None else None
            twin.data.qpos[twin.qpos_ids] = HOME if q is None else q
            # the real gripper is read as 0..100, the model gripper joint uses its range in rad
            percent = getattr(arm, "gripper_measured", None)
            if percent is not None:
                lo, hi = twin.model.jnt_range[gripper_joint]
                twin.data.qpos[gripper_qpos] = lo + np.clip(percent, 0, 100) / 100 * (hi - lo)
        mujoco.mj_forward(twin.model, twin.data)

        c = session.camera
        cam.azimuth, cam.elevation, cam.distance = c["azimuth"], c["elevation"], c["distance"]
        cam.lookat[:] = base_to_world(twin, np.array(c["lookat"]) * 1000)
        renderer.update_scene(twin.data, cam)
        plan, trail = session.plan, list(session.trail)
        if plan is not None:
            for path in plan["paths"]:
                add_line(renderer.scene, base_to_world(twin, path), green, 0.0012)
        step = max(1, len(trail) // 4000)
        for run in runs(trail[::step] if step > 1 else trail):
            add_line(renderer.scene, base_to_world(twin, run), red, 0.0011)
        image = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, "JPEG", quality=82)
        session.frame = buf.getvalue()
        time.sleep(max(1 / 20 - (time.perf_counter() - start), 0.005))


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------

# load_history : every saved run, newest first
def load_history():
    rows = []
    for f in HISTORY.glob("*/run.json"):
        try:
            rows.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            pass
    return sorted(rows, key=lambda r: r.get("run", ""), reverse=True)


def make_handler(session):
    files = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
    types = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
             ".css": "text/css; charset=utf-8", ".png": "image/png", ".csv": "text/csv; charset=utf-8",
             ".mp4": "video/mp4", ".webm": "video/webm"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        # send_file : with byte ranges, the browser needs them to seek in a video
        def send_file(self, f, ctype):
            data = f.read_bytes()
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if not m or not data:
                return self.send(200, data, ctype)
            start = int(m.group(1)) if m.group(1) else max(len(data) - int(m.group(2) or 0), 0)
            end = int(m.group(2)) if m.group(1) and m.group(2) else len(data) - 1
            end = min(end, len(data) - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data[start:end + 1])

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            path = url.path
            if path in files:
                f = STATIC / files[path]
                return self.send(200, f.read_bytes(), types[f.suffix])
            if path == "/api/state":
                return self.send(200, session.state(query))
            if path == "/api/frame.jpg":
                session.frame_wanted = time.time()
                for _ in range(40):   # first frame after start
                    if session.frame:
                        break
                    time.sleep(0.05)
                return self.send(200, session.frame, "image/jpeg")
            if path == "/api/ports":
                try:
                    from lerobot_arm import calibration_ids
                    ids = calibration_ids()
                except ImportError:
                    ids = []
                return self.send(200, {"ports": serial_ports(), "ids": ids})
            if path.startswith("/results/"):
                f = (ROOT / path.lstrip("/")).resolve()
                if f.is_file() and (ROOT / "results") in f.parents and f.suffix in types:
                    return self.send_file(f, types[f.suffix])
            self.send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            url = urlparse(self.path)
            if url.path == "/api/video":   # raw video bytes, not JSON
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    session.save_video(query.get("run"), query.get("ext"), self.rfile.read(length))
                    return self.send(200, {"ok": True})
                except UserError as e:
                    return self.send(400, {"error": str(e)})
            try:
                d = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self.send(400, {"error": "bad JSON"})
            actions = {
                "/api/connect": lambda: session.connect(d),
                "/api/disconnect": session.disconnect,
                "/api/plan": lambda: session.preview(d),
                "/api/run": lambda: session.run(d),
                "/api/simulate": lambda: session.simulate(d),
                "/api/stop": session.request_stop,
                "/api/move": lambda: session.move(d),
                "/api/home": session.home,
                "/api/rest": session.rest,
                "/api/down": lambda: session.set_down(bool(d.get("on"))),
                "/api/settings": lambda: session.settings(d),
                "/api/torque": lambda: session.set_torque(bool(d.get("on"))),
                "/api/clear": session.clear_trail,
                "/api/touch": lambda: session.touch(d),
                "/api/history/delete": lambda: session.delete_run(d.get("run")),
                "/api/camera": lambda: session.camera.update(
                    {k: d[k] for k in ("azimuth", "elevation", "distance", "lookat") if k in d}),
            }
            action = actions.get(urlparse(self.path).path)
            if action is None:
                return self.send(404, {"error": "not found"})
            try:
                result = action()
                self.send(200, result if isinstance(result, dict) else {"ok": True})
            except (UserError, PlanningError) as e:
                self.send(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                self.send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="web UI for the SO-101 Cartesian controller")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other computers (careful)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    session = Session()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"SO-101 web UI: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}  (Ctrl+C to quit)")
    try:
        render_loop(session)
    except KeyboardInterrupt:
        print()
    finally:
        session.shutdown()
        server.shutdown()


if __name__ == "__main__":
    main()
