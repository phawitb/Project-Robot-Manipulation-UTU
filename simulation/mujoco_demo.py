# Phase 3 simulation demo: Cartesian control of the SO-101 in MuJoCo
#
# examples (run from the project folder):
#   python simulation/mujoco_demo.py                       # square on the table plane
#   python simulation/mujoco_demo.py --task circle
#   python simulation/mujoco_demo.py --task text:UTU --size 40
#   python simulation/mujoco_demo.py --task waypoints      # option B: P1 -> ... -> PN
#   python simulation/mujoco_demo.py --all                 # every task, figures + summary for the report
#   mjpython simulation/mujoco_demo.py --viewer            # live 3D view (macOS needs mjpython)
#   python simulation/mujoco_demo.py --video results/square.mp4
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import mujoco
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
    ap.add_argument("--plane", default="table", choices=list(shapes.PLANES))
    ap.add_argument("--size", type=float, default=None, help="shape size in mm")
    ap.add_argument("--center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="centre of the drawing in mm (base frame)")
    ap.add_argument("--speed", type=float, default=30, help="peak tool speed in mm/s")
    ap.add_argument("--free", action="store_true", help="do not keep the tool pointing down")
    ap.add_argument("--pen-length", type=float, default=0, help="pen sticking out of the gripper (mm)")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer (mjpython on macOS)")
    ap.add_argument("--video", default=None, help="save an mp4 video of the run")
    ap.add_argument("--all", action="store_true", help="run all tasks and write a summary")
    ap.add_argument("--no-plot", action="store_true", help="do not show the figure window")
    return ap.parse_args()


# setup : controller and drawing plane for a task
def setup(task, args, arm, verbose=True):
    use_axis = not args.free and args.plane == "table" and task != "waypoints"
    ctrl = CartesianController(arm, max_speed=args.speed / 1000,
                               axis=DOWN if use_axis else None,
                               pen_length=args.pen_length / 1000 if use_axis else 0.0,
                               verbose=verbose)
    plane = dict(shapes.PLANES[args.plane])
    if args.center is not None:
        plane["origin"] = np.array(args.center) / 1000
    arm.pen = ctrl.point
    if task != "waypoints":
        # the pen only draws during the strokes
        arm.pen_down = lambda p: ctrl.segment.startswith("stroke")
    if verbose:
        print(f"\n=== {task} ({args.plane} plane, {'tool down' if use_axis else 'free orientation'}) ===")
    return ctrl, plane


# run_task : home -> task -> home, returns the controller (with the log) and the plane
def run_task(task, args, arm, verbose=True):
    ctrl, plane = setup(task, args, arm, verbose)
    ctrl.move_joints(HOME, "home")
    if task == "waypoints":
        results = ctrl.follow_waypoints(shapes.WAYPOINTS)
        print(f"reached {sum(r[0] for r in results)}/{len(results)} waypoints")
    else:
        size = None if args.size is None else args.size / 1000
        ctrl.draw(shapes.make_shape(task, size), plane)
    ctrl.move_joints(HOME, "home")
    return ctrl, plane


# save_video : run the task again off screen and save an mp4 (needs imageio + ffmpeg)
def save_video(task, args, filename):
    import imageio
    arm = MujocoArm(HOME)
    renderer = mujoco.Renderer(arm.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.2, 0.0, 0.06]
    cam.distance, cam.azimuth, cam.elevation = 0.6, 200, -40
    writer = imageio.get_writer(filename, fps=25)
    step = arm.command_q
    count = 0

    # step the simulation and save every second frame (50 Hz control, 25 fps video)
    def step_and_render(q):
        nonlocal count
        step(q)
        count += 1
        if count % 2 == 0:
            renderer.update_scene(arm.data, cam)
            arm.draw_trail(renderer.scene, reset=False)
            writer.append_data(renderer.render())

    arm.command_q = step_and_render
    run_task(task, args, arm, verbose=False)
    writer.close()
    print(f"video saved to {filename}")


def main():
    args = parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if args.no_plot or args.all:
        matplotlib.use("Agg")

    tasks = ALL_TASKS if args.all else [args.task]
    rows = []
    for task in tasks:
        name = task.replace(":", "_") + ("" if args.plane == "table" else f"_{args.plane}")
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
        if args.video:
            save_video(task, args, args.video if not args.all else str(FIGURES / f"sim_{name}.mp4"))
        arm.close()

    if args.all and rows:
        save_summary(rows, DATA / "sim_summary.csv")
        print(f"\nsummary saved to {DATA / 'sim_summary.csv'}")
    print(f"figures in {FIGURES}, data in {DATA}")
    if not (args.no_plot or args.all):
        plt.show()


if __name__ == "__main__":
    main()
