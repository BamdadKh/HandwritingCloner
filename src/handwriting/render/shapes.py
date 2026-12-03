"""Hand-drawn-looking geometry.

The wobble and overshoot amounts are placeholders until they can be measured
from real pages.
"""

import numpy as np

from ..ink.stroke import Stroke, resample

SPACING = 6.0


def wobble(points, rng: np.random.Generator, amount: float = 2.0) -> Stroke:
    """Resample a path and push it sideways by smooth random noise."""
    stroke = resample(Stroke(np.asarray(points, dtype=np.float64)), SPACING)
    n = len(stroke)
    if n < 3 or amount <= 0:
        return stroke
    knots = max(n // 12, 3)
    noise = np.stack(
        [np.interp(np.linspace(0, 1, n), np.linspace(0, 1, knots), rng.normal(0, amount, knots)) for _ in range(2)],
        axis=1,
    )
    return Stroke(stroke.xy + noise)


def line(start, end, rng, amount=2.0) -> list[Stroke]:
    return [wobble([start, end], rng, amount)]


def bezier(start, control, end, count=60) -> np.ndarray:
    t = np.linspace(0, 1, count)[:, None]
    start, control, end = (np.asarray(p, dtype=np.float64) for p in (start, control, end))
    return (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t**2 * end


def arrow(start, end, rng, curve=0.0, head=28.0, amount=2.0) -> list[Stroke]:
    """A shaft that bows by ``curve`` times its length, plus a two-sided head."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = end - start
    length = np.linalg.norm(direction)
    if length == 0:
        return []
    normal = np.array([-direction[1], direction[0]]) / length
    control = (start + end) / 2 + normal * curve * length
    shaft = bezier(start, control, end)
    tangent = end - control
    angle = np.arctan2(tangent[1], tangent[0])
    head = min(head, length * 0.4)
    barbs = [
        end + head * np.array([np.cos(a), np.sin(a)])
        for a in (angle + np.pi - 0.5, angle + np.pi + 0.5)
    ]
    return [wobble(shaft, rng, amount), wobble([barbs[0], end, barbs[1]], rng, amount / 3)]


def box(x0, y0, x1, y1, rng, amount=2.0) -> list[Stroke]:
    overshoot = rng.uniform(4, 12)
    path = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0 - overshoot)]
    return [wobble(path, rng, amount)]


def ellipse(center, rx, ry, rng, amount=2.0) -> list[Stroke]:
    start = rng.uniform(0, 2 * np.pi)
    t = np.linspace(start, start + 2 * np.pi * 1.04, 90)
    points = np.stack([center[0] + rx * np.cos(t), center[1] + ry * np.sin(t)], axis=1)
    return [wobble(points, rng, amount)]


def axes(x0, y0, x1, y1, rng) -> list[Stroke]:
    """Axes crossing at the bottom left of the given rectangle."""
    return arrow((x0, y1), (x1, y1), rng) + arrow((x0, y1), (x0, y0), rng)


def cross_out(x0, y0, x1, y1, rng) -> list[Stroke]:
    middle = (y0 + y1) / 2
    return line((x0 - 6, middle + rng.uniform(-6, 6)), (x1 + 6, middle + rng.uniform(-6, 6)), rng)
