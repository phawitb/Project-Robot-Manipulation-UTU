# Phase 3 hardware demo: Cartesian control of the real SO-101 with the LeRobot SDK
#
# Safety steps (from the project instructions):
#   - the whole task is planned and run in MuJoCo first; the robot only moves if that works
#   - start from a known pose (HOME), slow speeds, joint limits checked before every command
#   - LeRobot max_relative_target limits how far one command can be from the present position
#   - Ctrl+C stops the motion and holds the arm where it is
#
# examples (run from the project folder, find the port with: lerobot-find-port):
#   python hardware/lerobot_demo.py --port /dev/tty.usbmodemXXXX --id my_follower --check
#   python hardware/lerobot_demo.py --port ... --id ... --task square --dry-run
#   python hardware/lerobot_demo.py --port ... --id ... --task square
#   python hardware/lerobot_demo.py --port ... --id ... --task text:UTU --center 200 0 0 --pen-length 30
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import shapes
from analysis import plot_task, save_summary, summary_row
from forward_kinematics import forward_kinematics
from mujoco_arm import MujocoArm
from robot_control import DOWN, HOME, CartesianController, PlanningError

FIGURES = ROOT / "results" / "figures"
DATA = ROOT / "results" / "data"
HW_REACH_TOLERANCE = 0.010   # m, the real robot is less accurate than the simulation


def parse_args():
    ap = argparse.ArgumentParser(description="SO-101 Cartesian control demo on the real robot")
    ap.add_argument("--port", help="serial port of the follower arm")
    ap.add_argument("--id", default="so101_follower", help="LeRobot calibration id of the arm")
    ap.add_argument("--task", default="square",
                    help="square, rectangle, triangle, circle, star, figure8, text:WORD or waypoints")
    ap.add_argument("--plane", default="table", choices=list(shapes.PLANES))
    ap.add_argument("--size", type=float, default=None, help="shape size in mm")
    ap.add_argument("--center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="centre of the drawing in mm (base frame)")
    ap.add_argument("--speed", type=float, default=20, help="peak tool speed in mm/s")
    ap.add_argument("--free", action="store_true", help="do not keep the tool pointing down")
    ap.add_argument("--pen-length", type=float, default=0, help="pen sticking out of the gripper (mm)")
    ap.add_argument("--gripper", type=float, default=None, help="gripper command 0..100 (default: keep)")
    ap.add_argument("--max-step", type=float, default=5, help="LeRobot max_relative_target in deg")
    ap.add_argument("--check", action="store_true",
                    help="torque off, print joint angles and FK while you move the arm by hand")
    ap.add_argument("--dry-run", action="store_true", help="only plan and simulate, do not move the robot")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    return ap.parse_args()


def make_controller(arm, args, task):
    use_axis = not args.free and args.plane == "table" and task != "waypoints"
    return CartesianController(arm, max_speed=args.speed / 1000,
                               axis=DOWN if use_axis else None,
                               pen_length=args.pen_length / 1000 if use_axis else 0.0,
                               reach_tolerance=HW_REACH_TOLERANCE)


def drawing_plane(args):
    plane = dict(shapes.PLANES[args.plane])
    if args.center is not None:
        plane["origin"] = np.array(args.center) / 1000
    return plane


# run_task : HOME -> task -> HOME with the given robot (simulated or real)
def run_task(ctrl, args, task):
    ctrl.move_joints(HOME, "to HOME", check_height=False)
    if task == "waypoints":
        results = ctrl.follow_waypoints(shapes.WAYPOINTS)
        print(f"reached {sum(r[0] for r in results)}/{len(results)} waypoints")
    else:
        size = None if args.size is None else args.size / 1000
        ctrl.draw(shapes.make_shape(task, size), drawing_plane(args))
    ctrl.move_joints(HOME, "to HOME")


# simulate : same task in MuJoCo first, raises PlanningError if it can not be done
def simulate(args, task):
    print("1) checking the task in MuJoCo ...")
    arm = MujocoArm(HOME)
    ctrl = make_controller(arm, args, task)
    ctrl.verbose = False
    run_task(ctrl, args, task)
    row = summary_row(task, ctrl)
    print(f"   ok: {row['time_s']} s, path error rms {row['path_rms_mm']} mm in simulation")
    return ctrl


# check_mode : move the arm by hand and compare the printed FK with a ruler
def check_mode(arm):
    arm.torque_off()
    print("torque is off, move the arm by hand. Ctrl+C to stop.")
    try:
        while True:
            q = arm.read_q()
            p = forward_kinematics(q)[:3, 3]
            print(f"q = {np.round(np.rad2deg(q), 1)} deg   tool = {np.round(p * 1000, 1)} mm", end="\r")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()


def confirm(args, text):
    if not args.yes:
        input(f"{text} Press ENTER to continue (Ctrl+C to abort) ")


def main():
    args = parse_args()
    task = args.task
    name = task.replace(":", "_")
    FIGURES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    if not args.check:
        try:
            sim = simulate(args, task)
        except PlanningError as e:
            print("   planning failed, the robot will not move:", e)
            return
        if args.dry_run:
            plot_task(task, sim, drawing_plane(args), FIGURES / f"dryrun_{name}.png")
            print(f"dry run done, figure saved to {FIGURES / f'dryrun_{name}.png'}")
            return

    if args.port is None:
        sys.exit("--port is needed for the real robot (find it with lerobot-find-port)")
    from lerobot_arm import LeRobotArm
    print("2) connecting to the robot ...")
    arm = LeRobotArm(args.port, args.id, max_relative_deg=args.max_step, gripper=args.gripper)
    try:
        if args.check:
            check_mode(arm)
            return

        q_rest = arm.read_q()
        print(f"   rest pose: {np.round(np.rad2deg(q_rest), 1)} deg")
        ctrl = make_controller(arm, args, task)
        confirm(args, "3) The robot will move to HOME and run the task.")
        try:
            run_task(ctrl, args, task)
        except KeyboardInterrupt:
            arm.hold()
            print("\nstopped, the arm holds its position")
        except PlanningError as e:
            arm.hold()
            print("\nplanning failed on the robot, the arm holds its position:", e)

        ctrl.save_log(DATA / f"hw_{name}.csv")
        if ctrl.log:
            plot_task(task, ctrl, drawing_plane(args), FIGURES / f"hw_{name}.png")
            row = summary_row(task, ctrl)
            save_summary([row], DATA / f"hw_{name}_summary.csv")
            print(row)

        confirm(args, "4) The robot will go back to its rest pose and switch the torque off.")
        ctrl.verbose = True
        ctrl.move_joints(q_rest, "to rest", check_height=False)
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        arm.close()
        print("disconnected (torque off)")


if __name__ == "__main__":
    main()
