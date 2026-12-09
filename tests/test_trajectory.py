# Check the trajectory generation and the controller in MuJoCo
# run: python tests/test_trajectory.py   (or: pytest tests)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import shapes
import trajectory
from mujoco_arm import MujocoArm
from robot_control import DOWN, HOME, CartesianController, PlanningError, path_error

DT = 0.02


def test_quintic():
    assert trajectory.quintic(0) == 0 and trajectory.quintic(1) == 1
    assert trajectory.quintic_speed(0) == 0 and trajectory.quintic_speed(1) == 0
    tau = np.linspace(0, 1, 1001)
    assert np.isclose(np.max(trajectory.quintic_speed(tau)), trajectory.QUINTIC_PEAK)


def test_line_speed_limit():
    p0, p1 = [0.2, 0.0, 0.05], [0.25, 0.05, 0.05]
    t, p = trajectory.line(p0, p1, max_speed=0.03, dt=DT)
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / DT
    assert np.allclose(p[0], p0) and np.allclose(p[-1], p1)
    assert np.max(v) <= 0.03 * 1.001
    assert v[0] < 0.002 and v[-1] < 0.002   # starts and stops smoothly


def test_polyline_goes_through_corners():
    corners = shapes.to_3d(shapes.square(0.08)[0]["points"], shapes.PLANES["table"])
    t, p = trajectory.polyline(corners, 0.03, DT)
    for c in corners:
        assert np.min(np.linalg.norm(p - c, axis=1)) < 1e-9


def test_controller_square_in_mujoco():
    arm = MujocoArm(HOME)
    ctrl = CartesianController(arm, axis=DOWN, verbose=False)
    ctrl.draw(shapes.square(0.08), shapes.PLANES["table"])
    t, labels, p_des, q_cmd, q_meas, p_meas = ctrl.log_arrays()
    m = np.array([l.startswith("stroke") for l in labels])
    error = path_error(p_meas[m], p_des[m])
    print(f"square in MuJoCo: path error max {np.max(error) * 1000:.3f} mm")
    assert np.max(error) < 0.001
    reached, err = ctrl.move_to([0.22, 0.03, 0.08])
    assert reached


def test_unreachable_is_refused_before_moving():
    arm = MujocoArm(HOME)
    ctrl = CartesianController(arm, axis=DOWN, verbose=False)
    q_before = arm.read_q()
    try:
        ctrl.draw(shapes.circle(0.20), shapes.PLANES["table"])
        assert False, "should not be possible"
    except PlanningError as e:
        print("refused:", e)
    assert len(ctrl.log) == 0 and np.allclose(arm.read_q(), q_before)


if __name__ == "__main__":
    test_quintic()
    test_line_speed_limit()
    test_polyline_goes_through_corners()
    test_controller_square_in_mujoco()
    test_unreachable_is_refused_before_moving()
    print("all checks passed")
