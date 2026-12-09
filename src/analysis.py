# Error numbers and figures of a run (simulation and real robot)
import numpy as np
import matplotlib.pyplot as plt
import shapes
from forward_kinematics import JOINT_NAMES
from robot_control import path_error


# is_drawing : True for the samples where the pen is drawing
def is_drawing(labels):
    return np.array([l.startswith("stroke") or "->" in l for l in labels])


# errors : tracking error (same time) and path error (distance to the path)
def errors(ctrl):
    t, labels, p_des, q_cmd, q_meas, p_meas = ctrl.log_arrays()
    drawing = is_drawing(labels)
    track = np.linalg.norm(p_meas - p_des, axis=1)
    path = np.zeros(len(t))
    labels = np.array(labels)
    for label in set(labels[drawing]):
        m = labels == label
        path[m] = path_error(p_meas[m], p_des[m])
    return drawing, track, path


def summary_row(task, ctrl):
    drawing, track, path = errors(ctrl)
    if not drawing.any():
        drawing[:] = True   # nothing was drawn, use the whole run
    q_meas = ctrl.log_arrays()[4]
    qd = np.abs(np.diff(q_meas, axis=0)) / ctrl.dt
    return {
        "task": task,
        "time_s": round(float(ctrl.time), 1),
        "track_rms_mm": round(float(np.sqrt(np.mean(track[drawing] ** 2)) * 1000), 3),
        "track_max_mm": round(float(np.max(track[drawing]) * 1000), 3),
        "path_rms_mm": round(float(np.sqrt(np.mean(path[drawing] ** 2)) * 1000), 3),
        "path_max_mm": round(float(np.max(path[drawing]) * 1000), 3),
        "max_joint_speed_deg_s": round(float(np.rad2deg(np.max(qd))), 1),
    }


# plot_task : drawing, errors, joint angles and tool position in one figure
def plot_task(task, ctrl, plane, filename):
    t, labels, p_des, q_cmd, q_meas, p_meas = ctrl.log_arrays()
    drawing, track, path = errors(ctrl)

    fig = plt.figure(figsize=(12, 7.5))
    if task == "waypoints":
        ax = fig.add_subplot(2, 2, 1, projection="3d")
        ax.plot(*(p_des * 1000).T, "g-", lw=2, label="desired")
        ax.plot(*(p_meas * 1000).T, "r--", lw=1, label="actual")
        ax.scatter(*(shapes.WAYPOINTS * 1000).T, c="k", s=20)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.set_title("waypoint sequence")
    else:
        # 2D coordinates in the drawing plane
        o = np.array(plane["origin"], dtype=float)
        u = np.array(plane["u"], dtype=float)
        v = np.array(plane["v"], dtype=float)
        ax = fig.add_subplot(2, 2, 1)
        # plot every stroke on its own, so the pen-up moves are not drawn
        for label in sorted(set(l for l in labels if l.startswith("stroke"))):
            m = np.array([l == label for l in labels])
            d = p_des[m] - o
            a = p_meas[m] - o
            ax.plot(d @ u * 1000, d @ v * 1000, "g-", lw=3, alpha=0.5)
            ax.plot(a @ u * 1000, a @ v * 1000, "r-", lw=1)
        ax.plot([], [], "g-", lw=3, alpha=0.5, label="desired")
        ax.plot([], [], "r-", lw=1, label="actual")
        ax.set_aspect("equal")
        ax.set_xlabel("u (mm)")
        ax.set_ylabel("v (mm)")
        ax.set_title(f"{task} in the drawing plane")
    ax.legend(loc="upper right", fontsize=8)

    ax = fig.add_subplot(2, 2, 2)
    ax.plot(t, track * 1000, lw=0.8, label="tracking error")
    ax.plot(t[drawing], path[drawing] * 1000, ".", ms=2, label="path error")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("error (mm)")
    ax.set_title("position error")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 2, 3)
    for i in range(5):
        ax.plot(t, np.rad2deg(q_meas[:, i]), label=JOINT_NAMES[i])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("angle (deg)")
    ax.set_title("joint angles")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, p_meas * 1000)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position (mm)")
    ax.set_title("tool position")
    ax.legend(["x", "y", "z"], fontsize=8)

    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    return fig


def save_summary(rows, filename):
    with open(filename, "w") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")
