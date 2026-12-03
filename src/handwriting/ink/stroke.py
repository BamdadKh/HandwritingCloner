"""The stroke type shared by every part of the project."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Stroke:
    """One pen-down to pen-up movement.

    ``xy`` has shape (n, 2) with y pointing down. The other channels are
    optional arrays of length n.
    """

    xy: np.ndarray
    pressure: np.ndarray | None = None
    width: np.ndarray | None = None
    speed: np.ndarray | None = None

    def __post_init__(self):
        self.xy = np.asarray(self.xy, dtype=np.float64).reshape(-1, 2)
        for name in ("pressure", "width", "speed"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=np.float64)
                if len(value) != len(self.xy):
                    raise ValueError(f"{name} must have one value per point")
                setattr(self, name, value)

    def __len__(self):
        return len(self.xy)


def bounds(strokes: list[Stroke]) -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) over all points."""
    if not strokes:
        raise ValueError("no strokes")
    points = np.concatenate([s.xy for s in strokes])
    (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def translate_scale(strokes: list[Stroke], dx=0.0, dy=0.0, scale=1.0) -> list[Stroke]:
    """Scale about the origin, then move. Widths scale with the shape."""
    return [
        Stroke(
            s.xy * scale + (dx, dy),
            s.pressure,
            None if s.width is None else s.width * scale,
            s.speed,
        )
        for s in strokes
    ]


def resample(stroke: Stroke, spacing: float) -> Stroke:
    """Place points at even distances along the stroke, keeping both ends."""
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    if len(stroke) < 2:
        return stroke
    steps = np.linalg.norm(np.diff(stroke.xy, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(steps)])
    total = distance[-1]
    count = max(int(round(total / spacing)), 1) + 1 if total > 0 else 1
    target = np.linspace(0.0, total, count)

    def at_targets(values):
        return None if values is None else np.interp(target, distance, values)

    xy = np.stack([at_targets(stroke.xy[:, 0]), at_targets(stroke.xy[:, 1])], axis=1)
    return Stroke(xy, at_targets(stroke.pressure), at_targets(stroke.width), at_targets(stroke.speed))
