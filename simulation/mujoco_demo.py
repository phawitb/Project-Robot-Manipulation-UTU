# Phase 3 simulation demo: Cartesian control of the SO-101 in MuJoCo
#
# examples (run from the project folder):
#   python simulation/mujoco_demo.py                       # square on the table
#   python simulation/mujoco_demo.py --task circle
#   python simulation/mujoco_demo.py --task text:UTU --size 40
#   python simulation/mujoco_demo.py --task waypoints      # option B: P1 -> ... -> PN
#   python simulation/mujoco_demo.py --all                 # every task, figures + summary for the report
#   mjpython simulation/mujoco_demo.py --viewer            # live 3D view (macOS needs mjpython)
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import shapes
from analysis import plot_task, save_summary, summary_row
from mujoco_arm import MujocoArm
from robot_control import DOWN, HOME, CartesianController, PlanningError

FIGURES = ROOT / "results" / "figures"
DATA = ROOT / "results" / "data"
ALL_TASKS = ["square", "rectangle", "triangle", "circle", "star", "figure8", "text:UTU", "waypoints"]


def parse_args():
    ap = argparse.ArgumentParser(description="SO-101 Cartesian control demo in MuJoCo")
    ap.add_argument("--task", default="square",
                    help="square, rectangle, triangle, circle, star, figure8, text:WORD or waypoints")
    ap.add_argument("--size", type=float, default=None, help="shape size in mm")
    ap.add_argument("--center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="centre of the drawing in mm (base frame)")
    ap.add_argument("--speed", type=float, default=30, help="peak tool speed in mm/s")
    ap.add_argument("--pen-length", type=float, default=0, help="pen sticking out of the gripper (mm)")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer (mjpython on macOS)")
    ap.add_argument("--all", action="store_true", help="run all tasks and write a summary")
    ap.add_argument("--no-plot", action="store_true", help="do not show the figure window")
    return ap.parse_args()


# run_task : HOME -> task -> HOME, returns the controller (with the log) and the drawing plane
def run_task(task, args, arm):
    plane = dict(shapes.PLANES["table"])
    if args.center is not None:
        plane["origin"] = np.array(args.center) / 1000

    if task == "waypoints":
        # option B: 3D points, the tool can point in any direction
        ctrl = CartesianController(arm, max_speed=args.speed / 1000)
        print(f"\n=== {task} ===")
        ctrl.move_joints(HOME, "home")
        results = ctrl.follow_waypoints(shapes.WAYPOINTS)
        print(f"reached {sum(r[0] for r in results)}/{len(results)} waypoints")
    else:
        # option A: draw on the table with the tool pointing down
        ctrl = CartesianController(arm, max_speed=args.speed / 1000, axis=DOWN,
                                   pen_length=args.pen_length / 1000)
        print(f"\n=== {task} (table, tool down) ===")
        ctrl.move_joints(HOME, "home")
        size = None if args.size is None else args.size / 1000
        ctrl.draw(shapes.make_shape(task, size), plane)
    ctrl.move_joints(HOME, "home")
    return ctrl, plane


def main():
    args = parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if args.no_plot or args.all:
        matplotlib.use("Agg")

    if args.all:
        tasks = ALL_TASKS
    else:
        tasks = [args.task]

    rows = []
    for task in tasks:
        name = task.replace(":", "_")
        arm = MujocoArm(HOME, viewer=args.viewer)
        try:
            ctrl, plane = run_task(task, args, arm)
        except PlanningError as e:
            print("planning failed:", e)
            arm.close()
            continue
        ctrl.save_log(DATA / f"sim_{name}.csv")
        plot_task(task, ctrl, plane, FIGURES / f"sim_{name}.png")
        rows.append(summary_row(task, ctrl))
        print(rows[-1])
        arm.close()

    if args.all and rows:
        save_summary(rows, DATA / "sim_summary.csv")
        print(f"\nsummary saved to {DATA / 'sim_summary.csv'}")
    print(f"figures in {FIGURES}, data in {DATA}")
    if not (args.no_plot or args.all):
        plt.show()


if __name__ == "__main__":
    main()
