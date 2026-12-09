# Phase 3: Cartesian control of the SO-101

- **Team:** Group 5
- **Members:** Lassi Ahlstrand, Phawit Boonrat, Arvi Lehtonen
- **Course:** DTEK2101 Introduction to Robotic Manipulation
- **Demo video:** [youtube.com/watch?v=o83ardCkDY0](https://www.youtube.com/watch?v=o83ardCkDY0) (real SO-101 running all tasks)

A Cartesian controller for the SO-101 arm, built on our own FK (Phase 1), Jacobian and IK (Phase 2).
The robot draws shapes and letters on a plane (Option A) and also follows a 3D waypoint sequence P1 → … → PN (Option B).
The same controller runs in MuJoCo and on the real robot (LeRobot SDK).

For each task the controller:

1. builds a Cartesian path (lines, polygons, smooth curves, letters),
2. time-parametrises it with a quintic profile (zero speed and acceleration at the start and end, peak speed limit),
3. solves IK at every 50 Hz sample, warm started from the previous sample, and checks the whole plan **before** moving
   (IK converged, joint limits with margin, no joint jumps, tool above the table),
4. sends the joint commands to MuJoCo or to the real arm,
5. checks that each target was reached (measured FK position vs target), and logs the tracking and path errors.

Extras: a web UI for the simulation and the real robot, tool pointing down while drawing (IK with an extra axis constraint, wrist roll frozen), a stroke font for text,
smooth curves (circle, figure eight), a vertical "wall" plane, an interactive command line / keyboard interface,
MP4 videos, a dry-run mode and a joint check mode for the real robot.

## Setup

```bash
conda create -n irm python=3.12 -y && conda activate irm
pip install -r requirements.txt
```

For the real robot, install LeRobot with the Feetech servo driver (in the same environment):

```bash
git clone https://github.com/huggingface/lerobot.git
pip install -e "lerobot[feetech]"
```

The arm must be calibrated with LeRobot first (`lerobot-calibrate ... --robot.id=<id>`). Find the port with `lerobot-find-port`.

## Run the simulation

Run everything from this folder.

```bash
python tests/test_fk.py            # FK vs MuJoCo
python tests/test_ik.py            # Jacobian, IK, tool-down IK
python tests/test_trajectory.py    # trajectories and controller in MuJoCo
pytest tests                       # same tests with pytest

python simulation/mujoco_demo.py                         # square on the table
python simulation/mujoco_demo.py --task circle
python simulation/mujoco_demo.py --task text:UTU --size 40
python simulation/mujoco_demo.py --task star --plane wall
python simulation/mujoco_demo.py --task waypoints        # option B
python simulation/mujoco_demo.py --task square --video results/figures/square.mp4
python simulation/mujoco_demo.py --all                   # all tasks + results/data/sim_summary.csv
mjpython simulation/mujoco_demo.py --viewer              # live 3D view (on macOS the viewer needs mjpython)
```

Options: `--task`, `--plane table|wall`, `--size` (mm), `--center X Y Z` (mm), `--speed` (mm/s, default 30),
`--free` (do not keep the tool pointing down), `--pen-length` (mm), `--viewer`, `--video FILE`, `--all`, `--no-plot`.

`--size` means: side length for square and triangle, width for rectangle and figure8, **radius** for circle and star,
letter height for `text:WORD`. Letters A–Z, digits 0–9, `-` and space are supported.

Each run saves `results/data/sim_<task>.csv` (time, segment, desired/measured position, joint angles)
and `results/figures/sim_<task>.png` (drawing, errors, joint angles, tool position).

## Run on the real robot

Safety: clear the area around the arm, keep a hand on the power switch, start with small shapes and low speed.
The task is always planned and simulated in MuJoCo first; the robot only moves if that works.
`Ctrl+C` stops the motion and the arm holds its position.

```bash
# 1. check the joint mapping: torque off, move the arm by hand, compare the printed angles/FK
python hardware/lerobot_demo.py --port /dev/tty.usbmodemXXXX --id my_follower --check

# 2. plan + simulate only, robot does not move (figure: results/figures/dryrun_<task>.png)
python hardware/lerobot_demo.py --port /dev/tty.usbmodemXXXX --id my_follower --task square --dry-run

# 3. run: rest -> HOME -> task -> HOME -> rest (asks for ENTER before moving)
python hardware/lerobot_demo.py --port /dev/tty.usbmodemXXXX --id my_follower --task square --speed 15
python hardware/lerobot_demo.py --port ... --id ... --task text:G5 --center 200 0 10 --pen-length 30
```

Extra options: `--gripper 0..100` (gripper command, default keep current), `--max-step` (LeRobot `max_relative_target`
in degrees, default 5), `--yes` (do not ask). Results are saved as `results/data/hw_<task>.csv` and
`results/figures/hw_<task>.png`.

**Joint mapping.** With `use_degrees=True` LeRobot reports 0° at the middle of the calibrated range, which is the zero of
`so101_new_calib.xml` and of our FK. If a joint moves the wrong way or has an offset on your arm, set
`JOINT_SIGN` / `JOINT_OFFSET_DEG` in `src/lerobot_arm.py` (check with `--check`).

**Pen.** With the tool pointing down, a pen that sticks out `L` mm from the tool point is handled with `--pen-length L`;
then `--center` is the pen tip position. Set the `z` of `--center` to the paper height.

## Web UI (recommended for the demo)

```bash
python web_ui/server.py          # then open http://127.0.0.1:8000 in a browser
```

One page to simulate tasks and control the real robot (standard library HTTP server, no extra packages):

1. **Robot**: serial port and calibration id, then *Connect*. *Torque off* lets you move the arm by hand
   and compare the joint angles / FK; *Disconnect* first moves the arm back to its rest pose.
2. **Task**: square, rectangle, triangle, circle, star, figure 8, text or *Sketch* (draw your own lines with the
   mouse in the dashed area of the Drawing card, *Undo line* / *Clear sketch*) on the table, with *Pen past jaw* (how far the pen sticks out beyond the tip of the fixed jaw), pen lift
   and peak speed. The pen tip draws on the table (z = 0). The plan is checked
   automatically (IK, joint limits, jumps, table height). *1. Simulate* runs the task in MuJoCo in the 3D view
   (no robot needed); *2. Run on robot* is only enabled after a simulation with the same settings.
3. **Manual control** (robot): jog ±X/±Y/±Z (buttons or W/S, A/D, R/F keys), go to X Y Z, HOME, keep tool down.

The page shows a live 3D view (the simulation, or a digital twin of the robot from the measured joint angles, drag to
rotate, scroll to zoom), the planned path (green) and the drawn path (red), the joint angles against their limits,
the log and the history. Every run is kept in `results/history/<date>_<time>_<sim|real>_<task>/` (`run.json` with
the errors and settings, `figure.png`, `log.csv`). With the laptop camera on and *Record runs* ticked, the browser
records the camera while the robot runs a task and saves it there as `video.webm` (or `.mp4` in Safari). Click a run
in the *History* card to watch the video next to the figure.
Every card can be shown or hidden in the *Settings* menu, and moved by holding its title and dragging it.
**STOP** (button, Space or Esc) holds the arm where it is. The server listens on 127.0.0.1 only.

## Interactive control (terminal)

```bash
python interactive_control.py                       # simulation
mjpython interactive_control.py --viewer            # simulation with 3D view (macOS)
python interactive_control.py --robot real --port /dev/tty.usbmodemXXXX --id my_follower
```

Commands (mm, base frame): `where`, `goto X Y Z`, `jog DX DY DZ`, `joint X Y Z`, `draw SHAPE [SIZE]`,
`keys [STEP]` (w/s, a/d, r/f jog x, y, z; q back), `home`, `down on|off`, `speed V`, `save NAME`, `help`, `quit`.
Every move is planned first and refused if it is not reachable. With the tool pointing down the reachable workspace
is roughly x = 90–300 mm at z ≤ 50 mm (wrist flex limit), so draw low.

## Results (simulation)

| task | time (s) | tracking error rms / max (mm) | path error rms / max (mm) | max joint speed (°/s) |
|---|---|---|---|---|
| square | 29.3 | 0.164 / 0.247 | 0.115 / 0.175 | 34.3 |
| rectangle | 28.8 | 0.164 / 0.239 | 0.117 / 0.175 | 34.4 |
| triangle | 23.1 | 0.162 / 0.233 | 0.109 / 0.146 | 34.1 |
| circle | 23.4 | 0.156 / 0.218 | 0.106 / 0.16 | 34.2 |
| star | 34.8 | 0.16 / 0.244 | 0.11 / 0.155 | 34.3 |
| figure8 | 26.7 | 0.155 / 0.237 | 0.107 / 0.148 | 34.4 |
| text:UTU | 36.9 | 0.153 / 0.241 | 0.105 / 0.146 | 34.1 |
| waypoints | 51.3 | 0.172 / 0.296 | 0.11 / 0.209 | 34.2 |

Videos: `results/figures/sim_square.mp4`, `sim_text_UTU.mp4`, `sim_text_G5.mp4`, `sim_star_wall.mp4`.

## Files

```
Phase3_TeamGroup5/
├── README.md, requirements.txt
├── interactive_control.py     interactive command line / keyboard control (sim or real)
├── web_ui/                    web interface: server.py (HTTP + MuJoCo view), static/ (page)
├── src/
│   ├── forward_kinematics.py  FK (Phase 1)
│   ├── jacobian.py            geometric Jacobian (Phase 2)
│   ├── inverse_kinematics.py  DLS IK (Phase 2) + IK with a tool axis constraint (Phase 3)
│   ├── trajectory.py          quintic time scaling, lines, polylines, joint moves
│   ├── shapes.py              shapes, stroke font, drawing planes, waypoints
│   ├── robot_control.py       CartesianController: plan (IK + checks), execute, check reached, log
│   ├── mujoco_arm.py          MuJoCo robot interface (+ pen trail)
│   ├── lerobot_arm.py         real SO-101 interface through LeRobot
│   └── analysis.py            errors, figures, summary table
├── simulation/mujoco_demo.py  simulation demo
├── hardware/lerobot_demo.py   hardware demo (check, dry run, run)
├── tests/                     test_fk.py, test_ik.py, test_trajectory.py
├── assets/                    SO-101 MuJoCo model (so101_new_calib.xml, scene.xml, meshes)
└── results/                   figures/ (png, mp4) and data/ (csv)
```
