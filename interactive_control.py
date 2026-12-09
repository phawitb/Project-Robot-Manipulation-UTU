# Interactive Cartesian control of the SO-101 (simulation or real robot)
# Type commands (positions in mm, base frame) or use the keyboard to jog the tool.
#
#   python interactive_control.py                          # MuJoCo, no window
#   mjpython interactive_control.py --viewer               # MuJoCo with 3D view (macOS: mjpython)
#   python interactive_control.py --robot real --port /dev/tty.usbmodemXXXX --id my_follower
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import shapes
from robot_control import DOWN, HOME, CartesianController, PlanningError

HELP = """commands (mm, base frame):
  where               tool position and joint angles
  goto X Y Z          straight line to (X, Y, Z)
  jog DX DY DZ        straight line by (DX, DY, DZ)
  joint X Y Z         go to (X, Y, Z) with joint interpolation
  draw SHAPE [SIZE]   draw a shape around the current position (square, circle, star, text:HI, ...)
  keys [STEP]         jog with the keyboard: w/s = x, a/d = y, r/f = z, q = back (STEP mm, default 5)
  home                go to the HOME pose
  down on|off         keep the tool pointing down (on) or free orientation (off)
  speed V             peak tool speed in mm/s
  save NAME           save the log to results/data/NAME.csv
  help, quit"""


def parse_args():
    ap = argparse.ArgumentParser(description="interactive Cartesian control of the SO-101")
    ap.add_argument("--robot", default="sim", choices=["sim", "real"])
    ap.add_argument("--viewer", action="store_true", help="MuJoCo viewer (sim only, mjpython on macOS)")
    ap.add_argument("--port", help="serial port of the real arm")
    ap.add_argument("--id", default="so101_follower", help="LeRobot calibration id")
    ap.add_argument("--speed", type=float, default=20, help="peak tool speed in mm/s")
    return ap.parse_args()


# read_key : one key press without ENTER (macOS / Linux terminal)
def read_key():
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def key_mode(ctrl, step):
    moves = {"w": [step, 0, 0], "s": [-step, 0, 0], "a": [0, step, 0],
             "d": [0, -step, 0], "r": [0, 0, step], "f": [0, 0, -step]}
    print(f"w/s = +x/-x, a/d = +y/-y, r/f = +z/-z ({step} mm), q = back")
    while True:
        key = read_key().lower()
        if key in ("q", "\x03"):
            return
        if key in moves:
            target = ctrl.position() + np.array(moves[key]) / 1000
            try:
                ctrl.move_to(target)
            except PlanningError as e:
                print("  cannot go there:", e)


def where(ctrl):
    q = ctrl.robot.read_q()
    print(f"  tool = {np.round(ctrl.point(q) * 1000, 1)} mm, q = {np.round(np.rad2deg(q), 1)} deg")


def main():
    args = parse_args()
    if args.robot == "sim":
        from mujoco_arm import MujocoArm
        arm = MujocoArm(HOME, viewer=args.viewer)
        q_rest = HOME
    else:
        from lerobot_arm import LeRobotArm
        if args.port is None:
            sys.exit("--port is needed for the real robot")
        arm = LeRobotArm(args.port, args.id)
        q_rest = arm.read_q()

    ctrl = CartesianController(arm, max_speed=args.speed / 1000, axis=None)
    ctrl.reach_tolerance = 0.003 if args.robot == "sim" else 0.010
    arm.pen = ctrl.point
    arm.pen_down = lambda p: ctrl.segment.startswith("stroke")
    ctrl.move_joints(HOME, "to HOME", check_height=False)
    print(HELP)
    try:
        while True:
            try:
                words = input("> ").split()
            except EOFError:
                break
            if not words:
                continue
            cmd, vals = words[0].lower(), words[1:]
            try:
                if cmd in ("quit", "exit", "q"):
                    break
                elif cmd == "help":
                    print(HELP)
                elif cmd == "where":
                    where(ctrl)
                elif cmd in ("goto", "jog", "joint"):
                    v = np.array([float(x) for x in vals[:3]]) / 1000
                    target = ctrl.position() + v if cmd == "jog" else v
                    ctrl.move_to(target, mode="joint" if cmd == "joint" else "line")
                elif cmd == "draw":
                    size = float(vals[1]) / 1000 if len(vals) > 1 else None
                    plane = dict(shapes.PLANES["table"], origin=ctrl.position())
                    ctrl.draw(shapes.make_shape(vals[0], size), plane)
                elif cmd == "keys":
                    key_mode(ctrl, float(vals[0]) if vals else 5.0)
                elif cmd == "home":
                    ctrl.move_joints(HOME, "to HOME")
                elif cmd == "down":
                    on = not vals or vals[0] == "on"
                    old_axis = ctrl.axis
                    ctrl.axis = DOWN if on else None
                    if on:   # turn the tool down where it is now
                        try:
                            ctrl.move_to(ctrl.position(), mode="joint")
                        except PlanningError:
                            ctrl.axis = old_axis
                            raise
                elif cmd == "speed":
                    ctrl.max_speed = float(vals[0]) / 1000
                elif cmd == "save":
                    filename = ROOT / "results" / "data" / f"{vals[0] if vals else 'interactive'}.csv"
                    ctrl.save_log(filename)
                    print("  saved", filename)
                else:
                    print("  unknown command, type help")
            except PlanningError as e:
                print("  cannot do that:", e)
            except (ValueError, IndexError) as e:
                print("  bad command:", e)
    except KeyboardInterrupt:
        print()
    finally:
        if args.robot == "real":
            arm.hold()
            print("going back to the rest pose ...")
            ctrl.move_joints(q_rest, "to rest", check_height=False)
        arm.close()


if __name__ == "__main__":
    main()
