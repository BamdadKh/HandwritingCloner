"""Conversion between strokes and the pen model's (dx, dy, pen_up) sequence.

``pen_up`` is 1 on the last point of a stroke. The first row has a zero offset.
"""

import numpy as np

from .stroke import Stroke, bounds, resample, translate_scale

# Distance between points, as a fraction of line height.
SPACING = 0.08


def line_height(strokes: list[Stroke]) -> float:
    """Height of a line of writing, ignoring the most extreme points."""
    y = np.concatenate([s.xy[:, 1] for s in strokes])
    height = float(np.percentile(y, 95) - np.percentile(y, 5))
    if height > 0:
        return height
    x0, y0, x1, y1 = bounds(strokes)
    return max(x1 - x0, y1 - y0, 1.0)


def normalize_line(strokes: list[Stroke], spacing: float = SPACING) -> list[Stroke]:
    """Scale a line to unit height, start it at x=0 and space points evenly."""
    # Measure height on evenly spaced points so slow, dense parts don't dominate.
    x0, y0, x1, y1 = bounds(strokes)
    rough = max(x1 - x0, y1 - y0, 1.0) / 500
    height = line_height([resample(s, rough) for s in strokes])
    middle = float(np.median(np.concatenate([s.xy[:, 1] for s in strokes])))
    moved = translate_scale(strokes, -x0 / height, -middle / height, 1 / height)
    return [resample(s, spacing) for s in moved]


def to_offsets(strokes: list[Stroke]) -> np.ndarray:
    """Shape (n, 3): dx, dy, pen_up."""
    strokes = [s for s in strokes if len(s)]
    if not strokes:
        return np.zeros((0, 3), dtype=np.float32)
    points = np.concatenate([s.xy for s in strokes])
    pen_up = np.zeros(len(points))
    pen_up[np.cumsum([len(s) for s in strokes]) - 1] = 1
    deltas = np.diff(points, axis=0, prepend=points[:1])
    return np.column_stack([deltas, pen_up]).astype(np.float32)


def from_offsets(offsets: np.ndarray) -> list[Stroke]:
    """Inverse of :func:`to_offsets`, with the first point at the origin."""
    offsets = np.asarray(offsets, dtype=np.float64)
    if not len(offsets):
        return []
    points = np.cumsum(offsets[:, :2], axis=0)
    ends = np.flatnonzero(offsets[:, 2] > 0.5) + 1
    return [Stroke(part) for part in np.split(points, ends) if len(part)]
