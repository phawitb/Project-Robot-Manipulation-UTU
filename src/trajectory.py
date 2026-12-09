# Trajectory generation for the SO-101 (Phase 3)
# Cartesian paths are made of straight lines (polylines) with quintic time scaling,
# so the tool starts and stops with zero velocity and zero acceleration.
# Joint-space moves (for example going to the start pose) use the same scaling.
import numpy as np

# quintic time scaling and its derivative: s(0)=0, s(1)=1, s' = s'' = 0 at both ends
def quintic(tau):
    tau = np.clip(tau, 0, 1)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5

def quintic_speed(tau):
    tau = np.clip(tau, 0, 1)
    return 30 * tau**2 - 60 * tau**3 + 30 * tau**4

# peak of quintic_speed (at tau = 0.5): v_peak = 1.875 * L / T
QUINTIC_PEAK = 1.875

# duration : time so that the peak speed is max_speed, but at least min_time
def duration(length, max_speed, min_time=0.5):
    return max(QUINTIC_PEAK * length / max_speed, min_time)

# sample_times : time stamps 0, dt, 2dt, ..., T (always includes T)
def sample_times(T, dt):
    n = max(int(np.ceil(T / dt)), 1)
    return np.linspace(0, T, n + 1)

# line : straight line p0 -> p1, returns times (s) and positions (n x 3)
def line(p0, p1, max_speed, dt, min_time=0.5):
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    T = duration(np.linalg.norm(p1 - p0), max_speed, min_time)
    t = sample_times(T, dt)
    s = quintic(t / T)
    return t, p0 + s[:, None] * (p1 - p0)

# polyline : move through points (n x 3)
# smooth=False -> stop at every corner (square, triangle, ...)
# smooth=True  -> one quintic over the whole arc length (circle, curves)
def polyline(points, max_speed, dt, smooth=False, min_time=0.5):
    points = np.array(points, dtype=float)
    if len(points) < 2:
        return np.zeros(1), points.copy()

    if not smooth:
        times = [np.zeros(1)]
        path = [points[:1]]
        for k in range(len(points) - 1):
            if np.linalg.norm(points[k + 1] - points[k]) < 1e-9:
                continue
            t, p = line(points[k], points[k + 1], max_speed, dt, min_time)
            times.append(times[-1][-1] + t[1:])
            path.append(p[1:])
        return np.concatenate(times), np.vstack(path)

    # arc length of every corner point
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    T = duration(arc[-1], max_speed, min_time)
    t = sample_times(T, dt)
    s = quintic(t / T) * arc[-1]
    path = np.column_stack([np.interp(s, arc, points[:, i]) for i in range(3)])
    return t, path

# joint_move : quintic move in joint space q0 -> q1, returns times and q (n x 5)
def joint_move(q0, q1, max_joint_speed, dt, min_time=0.5):
    q0 = np.array(q0, dtype=float)
    q1 = np.array(q1, dtype=float)
    T = duration(np.max(np.abs(q1 - q0)), max_joint_speed, min_time)
    t = sample_times(T, dt)
    s = quintic(t / T)
    return t, q0 + s[:, None] * (q1 - q0)
