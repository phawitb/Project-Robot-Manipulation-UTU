# Shapes and letters for the Phase 3 demo
# A shape is a list of strokes. A stroke is drawn without lifting the pen:
#   {"points": (n x 2) array in metres, "smooth": True/False}
# The 2D points are in a drawing plane (u = right, v = up) centred at (0, 0).
# to_3d() puts the strokes into the robot base frame.
import numpy as np

# stroke : helper to make one stroke
def stroke(points, smooth=False):
    return {"points": np.array(points, dtype=float), "smooth": smooth}

# polygon : closed polygon through the corners (corners are stops)
def polygon(corners):
    corners = np.array(corners, dtype=float)
    return [stroke(np.vstack([corners, corners[:1]]))]

def square(size=0.08):
    h = size / 2
    return polygon([[-h, -h], [h, -h], [h, h], [-h, h]])

def rectangle(width=0.10, height=0.06):
    w, h = width / 2, height / 2
    return polygon([[-w, -h], [w, -h], [w, h], [-w, h]])

# triangle : equilateral, centred on its centroid
def triangle(size=0.08):
    r = size / np.sqrt(3)
    angles = np.deg2rad([90, 210, 330])
    return polygon(np.column_stack([r * np.cos(angles), r * np.sin(angles)]))

# circle : one smooth stroke, starts and ends at the right side
def circle(radius=0.04, n=180):
    a = np.linspace(0, 2 * np.pi, n + 1)
    return [stroke(np.column_stack([radius * np.cos(a), radius * np.sin(a)]), smooth=True)]

# star : five-pointed star drawn in one stroke
def star(radius=0.045):
    angles = np.deg2rad(90 + 144 * np.arange(6))
    return [stroke(np.column_stack([radius * np.cos(angles), radius * np.sin(angles)]))]

# figure_eight : lemniscate of Gerono, one smooth stroke
def figure_eight(width=0.10, n=240):
    a = np.linspace(0, 2 * np.pi, n + 1)
    return [stroke(np.column_stack([width / 2 * np.sin(a), width / 4 * np.sin(2 * a)]), smooth=True)]


# Simple stroke font on a 4 x 6 grid (x = 0..4, y = 0..6)
_O = [(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)]
_P = [(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)]
FONT = {
    "A": [[(0, 0), (2, 6), (4, 0)], [(1, 3), (3, 3)]],
    "B": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)],
          [(3, 3), (4, 2), (4, 1), (3, 0), (0, 0)]],
    "C": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]],
    "D": [[(0, 0), (0, 6), (2, 6), (4, 4), (4, 2), (2, 0), (0, 0)]],
    "E": [[(4, 6), (0, 6), (0, 0), (4, 0)], [(0, 3), (3, 3)]],
    "F": [[(4, 6), (0, 6), (0, 0)], [(0, 3), (3, 3)]],
    "G": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 3), (2, 3)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "I": [[(1, 6), (3, 6)], [(2, 6), (2, 0)], [(1, 0), (3, 0)]],
    "J": [[(4, 6), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "K": [[(0, 0), (0, 6)], [(4, 6), (0, 2)], [(4 / 3, 10 / 3), (4, 0)]],
    "L": [[(0, 6), (0, 0), (4, 0)]],
    "M": [[(0, 0), (0, 6), (2, 3), (4, 6), (4, 0)]],
    "N": [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    "O": [_O],
    "P": [_P],
    "Q": [_O, [(2.5, 1.5), (4, 0)]],
    "R": [_P, [(2, 3), (4, 0)]],
    "S": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3), (3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "T": [[(0, 6), (4, 6)], [(2, 6), (2, 0)]],
    "U": [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)]],
    "V": [[(0, 6), (2, 0), (4, 6)]],
    "W": [[(0, 6), (1, 0), (2, 4), (3, 0), (4, 6)]],
    "X": [[(0, 0), (4, 6)], [(0, 6), (4, 0)]],
    "Y": [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]],
    "Z": [[(0, 6), (4, 6), (0, 0), (4, 0)]],
    "0": [_O, [(0, 1), (4, 5)]],
    "1": [[(1, 5), (2, 6), (2, 0)], [(1, 0), (3, 0)]],
    "2": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (0, 0), (4, 0)]],
    "3": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (1, 3)],
          [(3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "4": [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    "5": [[(4, 6), (0, 6), (0, 3), (3, 3), (4, 2), (4, 1), (3, 0), (0, 0)]],
    "6": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3), (0, 3)]],
    "7": [[(0, 6), (4, 6), (1, 0)]],
    "8": [[(1, 3), (0, 4), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (1, 3),
           (0, 2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3)]],
    "9": [[(4, 3), (1, 3), (0, 4), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "-": [[(1, 3), (3, 3)]],
    " ": [],
}
LETTER_WIDTH = 4
LETTER_SPACE = 2

# text : strokes for a word, letters are `height` metres high, centred at (0, 0)
def text(word, height=0.04):
    unit = height / 6
    width = len(word) * (LETTER_WIDTH + LETTER_SPACE) - LETTER_SPACE
    strokes = []
    for k, ch in enumerate(word.upper()):
        if ch not in FONT:
            raise ValueError(f"letter {ch!r} is not in the font")
        x0 = k * (LETTER_WIDTH + LETTER_SPACE) - width / 2
        for pts in FONT[ch]:
            pts = np.array(pts, dtype=float)
            strokes.append(stroke(unit * (pts + [x0, -3])))
    return strokes

SHAPES = {
    "square": square,
    "rectangle": rectangle,
    "triangle": triangle,
    "circle": circle,
    "star": star,
    "figure8": figure_eight,
}

# make_shape : shape by name, "text:HELLO" gives letters
def make_shape(name, size=None):
    if name.startswith("text:"):
        return text(name[5:]) if size is None else text(name[5:], size)
    if name not in SHAPES:
        raise ValueError(f"unknown shape {name!r}, use one of {list(SHAPES)} or text:WORD")
    return SHAPES[name]() if size is None else SHAPES[name](size)


# Drawing planes in the base frame: origin, u (right) and v (up) directions.
# normal = u x v points away from the paper (used for lifting the pen).
# "table": horizontal, text can be read standing in front of the robot (camera side)
# "wall":  vertical plane in front of the robot, read from behind the robot
PLANES = {
    "table": {"origin": [0.20, 0.0, 0.05], "u": [0, 1, 0], "v": [-1, 0, 0]},
    "wall": {"origin": [0.25, 0.0, 0.15], "u": [0, -1, 0], "v": [0, 0, 1]},
}

def plane_normal(plane):
    return np.cross(plane["u"], plane["v"])

# to_3d : 2D points (n x 2) -> base frame points (n x 3)
def to_3d(points2d, plane):
    o = np.array(plane["origin"], dtype=float)
    u = np.array(plane["u"], dtype=float)
    v = np.array(plane["v"], dtype=float)
    points2d = np.atleast_2d(points2d)
    return o + points2d[:, :1] * u + points2d[:, 1:2] * v


# Option B: a 3D waypoint sequence P1 -> P2 -> ... -> PN (metres, base frame)
WAYPOINTS = np.array([
    [0.20, 0.00, 0.05],
    [0.26, 0.08, 0.05],
    [0.26, 0.08, 0.15],
    [0.18, 0.12, 0.10],
    [0.15, -0.10, 0.05],
    [0.26, -0.08, 0.12],
    [0.20, 0.00, 0.05],
])
