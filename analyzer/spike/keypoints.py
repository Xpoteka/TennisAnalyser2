"""Refine manually selected, unobstructed strips of paint and post caps at native size."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from court import POINTS


def load_points(path: Path):
    data = json.loads(path.read_text())
    size = np.asarray(data["size"])
    for name, point in data["points"].items():
        uv = np.asarray(point["xy"], float)
        if (name not in POINTS or not point["method"] or uv.shape != (2,)
                or not np.all((0 <= uv) & (uv < size))):
            raise ValueError(f"Invalid keypoint {name}")
    return data


def peak(profiles, polarity):
    """Strongest signed transition per scan. Parabolic interpolation of first differences."""
    g = polarity * np.diff(profiles.astype(float), axis=1)
    i = g[:, 1:-1].argmax(axis=1) + 1
    a, b, c = g[np.arange(len(i))[:, None], i[:, None] + [-1, 0, 1]].T
    offset = (c - a) / np.maximum(2 * (2 * b - a - c), 1)
    return i + 0.5 + offset, b >= 15


def fit_edge(red, strip):
    """[x0,y0,x1,y1,polarity]. Scan along the minor axis. Zero means stripe centre."""
    x0, y0, x1, y1, polarity = strip
    vertical = abs(y1 - y0) > abs(x1 - x0)
    if vertical:
        red = red.T
        x0, y0, x1, y1 = y0, x0, y1, x1
    x = np.arange(x0, x1 + 1)
    y = np.rint(np.linspace(y0, y1, len(x))).astype(int)
    if (len(x) < 5 or x0 < 0 or x1 >= red.shape[1] or y.min() < 5
            or y.max() + 5 >= red.shape[0]):
        raise ValueError(f"Invalid strip {strip}")
    profiles = red[y[:, None] + np.arange(-5, 6), x[:, None]]
    pos, good = peak(profiles, polarity or 1)
    if not polarity:
        other, ok = peak(profiles, -1)
        good &= ok & (pos < other)
        pos = (pos + other) / 2
    if good.mean() < 0.6:
        raise ValueError(f"Insufficient contrast on {strip}")
    # Centre x before fitting to keep the slope and intercept well conditioned.
    mid = x.mean()
    design = np.column_stack((x[good] - mid, np.ones(good.sum())))
    target = (y + pos - 5)[good]
    fit = least_squares(lambda p: design @ p - target, [0, target.mean()],
                        loss="soft_l1", f_scale=0.3)
    slope, intercept = fit.x
    line = [-1, slope] if vertical else [slope, -1]
    rms = np.sqrt(np.mean(fit.fun ** 2) / (1 + slope ** 2))
    return [*line, mid * slope - intercept], round(float(rms), 3)


def intersect(a, b):
    matrix = np.array([a, b])
    if abs(np.linalg.det(matrix[:, :2])) < 0.05:
        raise ValueError("Edges nearly parallel")
    return np.linalg.solve(matrix[:, :2], matrix[:, 2])


def refine(red, seed):
    # Ground: two strips. Post: cap, left and right edges, midpoint of cap corners.
    lines, rms = zip(*(fit_edge(red, strip) for strip in seed))
    xy = np.mean([intersect(lines[0], side) for side in lines[1:]], axis=0)
    return {"xy": xy.round(4).tolist(), "method": "cap_midpoint" if len(seed) == 3 else "edges",
            "strip_rms_px": rms}
