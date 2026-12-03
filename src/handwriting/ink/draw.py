"""Preview images of strokes."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .stroke import Stroke, bounds, translate_scale


def draw(
    strokes: list[Stroke],
    size: tuple[int, int],
    line_width: float = 2.5,
    supersample: int = 2,
) -> Image.Image:
    """Black strokes on white, with coordinates taken as pixels.

    A stroke with width values (quarter pixels, as in ``.rm`` files) is drawn
    that thick. Otherwise pressure values (0 to 1) vary ``line_width``.
    """
    image = Image.new("L", (size[0] * supersample, size[1] * supersample), 255)
    pen = ImageDraw.Draw(image)
    for stroke in strokes:
        points = stroke.xy * supersample
        if stroke.width is not None:
            widths = np.maximum(stroke.width / 4, 1.0)
        elif stroke.pressure is None:
            widths = np.full(len(points), line_width)
        else:
            widths = line_width * (0.5 + np.clip(stroke.pressure, 0, 1))
        widths = widths * supersample
        for i, (x, y) in enumerate(points):
            r = widths[i] / 2
            pen.ellipse((x - r, y - r, x + r, y + r), fill=0)
            if i:
                width = max(int(round((widths[i - 1] + widths[i]) / 2)), 1)
                pen.line([tuple(points[i - 1]), (x, y)], fill=0, width=width)
    return image.resize(size, Image.Resampling.LANCZOS)


def fit(strokes: list[Stroke], width: int = 1404, margin: int = 40) -> tuple[list[Stroke], tuple[int, int]]:
    """Move and scale strokes to fill an image of the given width."""
    x0, y0, x1, y1 = bounds(strokes)
    # A lone dot or upright line must not be blown up without limit.
    scale = (width - 2 * margin) / max(x1 - x0, y1 - y0, 100.0)
    height = int(np.ceil((y1 - y0) * scale)) + 2 * margin
    moved = translate_scale(strokes, margin - x0 * scale, margin - y0 * scale, scale)
    return moved, (width, height)


def save_fitted(strokes: list[Stroke], path: str | Path, width: int = 1404) -> None:
    """Save a preview scaled to the image width. Pressure is scaled to 0-1."""
    if not strokes:
        raise ValueError("nothing to draw")
    fitted, size = fit(strokes, width)
    peak = max((s.pressure.max() for s in fitted if s.pressure is not None), default=1)
    if peak > 1:
        for stroke in fitted:
            if stroke.pressure is not None:
                stroke.pressure = stroke.pressure / peak
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draw(fitted, size).save(path)
