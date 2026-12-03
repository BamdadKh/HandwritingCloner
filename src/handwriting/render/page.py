"""The page description format and its renderer.

Positions are fractions of page width and height, from the top left. Items:

- ``text``: ``at``, ``text``
- ``math``: ``at``, ``latex`` (the subset in :mod:`handwriting.maths.parse`)
- ``box``, ``circle``, ``cross_out``: ``around`` (an item id) or ``from``/``to``
- ``line``, ``arrow``: ``from``, ``to`` (point or item id), arrow ``curve``
- ``axes``: ``from``, ``to``
- ``curve``: ``points``
"""

import warnings
from collections.abc import Callable

import numpy as np

from ..ink.stroke import Stroke, bounds, translate_scale
from ..maths.layout import layout_math
from ..maths.library import SymbolLibrary
from ..maths.parse import MathError
from . import shapes

PAGE_SIZE = (1404, 1872)
LINE_HEIGHT = 48.0
# Pixels per em of math. Capitals are 0.7 em, so this matches text and is a bit larger.
MATH_EM = 60.0
# Math wider than this many pages would be unreadable once shrunk to fit.
MAX_SHRINK = 2.5
GAP = 12.0

_WRITTEN = {"text": "text", "math": "latex"}
_ENCLOSING = {"box", "circle", "cross_out"}
_CONNECTING = {"line", "arrow", "axes"}

# Takes a string and returns strokes for one line, about 1 unit tall.
TextWriter = Callable[[str], list[Stroke]]
# Adds pressure and width to strokes whose line height is the second argument.
Presser = Callable[[list[Stroke], float], list[Stroke]]


class PageError(ValueError):
    """The page description is not usable."""


def _is_point(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and -0.5 <= v <= 1.5 for v in value)
    )


def validate_page(page: dict) -> list[dict]:
    """Return the items, or raise :class:`PageError` saying what is wrong."""
    items = page.get("items") if isinstance(page, dict) else None
    if not isinstance(items, list):
        raise PageError("page needs an 'items' list")
    kinds = set(_WRITTEN) | _ENCLOSING | _CONNECTING | {"curve"}
    written, seen = set(), set()
    for item in items:
        if not isinstance(item, dict) or item.get("type") not in kinds:
            raise PageError(f"unknown item: {item!r}")
        if "id" in item:
            if not isinstance(item["id"], str) or item["id"] in seen:
                raise PageError(f"ids must be unique strings: {item['id']!r}")
            seen.add(item["id"])
        if item["type"] in _WRITTEN:
            field = _WRITTEN[item["type"]]
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise PageError(f"{item['type']} needs '{field}'")
            if not _is_point(item.get("at")) or not all(0 <= v <= 1 for v in item["at"]):
                raise PageError(f"{item['type']} needs 'at' as [x, y] on the page")
            written.add(item.get("id"))
            if item["type"] == "math":
                # Lay it out once, so unreadable math is rejected here and not mid-page.
                try:
                    strokes = layout_math(item[field], np.random.default_rng(0))
                except MathError as error:
                    raise PageError(f"unreadable math {item[field]!r}: {error}") from None
                if strokes:
                    x0, y0, x1, y1 = bounds(strokes)
                    if (x1 - x0) * MATH_EM > MAX_SHRINK * PAGE_SIZE[0] or (y1 - y0) * MATH_EM > PAGE_SIZE[1]:
                        raise PageError(f"math too large for the page, split it: {item[field][:60]!r}")

    def check_end(value, kind):
        if isinstance(value, str):
            if value not in written:
                raise PageError(f"{kind} refers to missing text or math item {value!r}")
        elif not _is_point(value):
            raise PageError(f"{kind} needs [x, y] or an item id, got {value!r}")

    for item in items:
        kind = item["type"]
        if kind in _ENCLOSING and "around" in item:
            if not isinstance(item["around"], str):
                raise PageError(f"{kind} 'around' must be an item id")
            check_end(item["around"], kind)
        elif kind in _ENCLOSING:
            for key in ("from", "to"):
                if not _is_point(item.get(key)):
                    raise PageError(f"{kind} needs 'around', or 'from' and 'to' points")
        elif kind in _CONNECTING:
            check_end(item.get("from"), kind)
            check_end(item.get("to"), kind)
            if kind == "axes" and not (_is_point(item["from"]) and _is_point(item["to"])):
                raise PageError("axes needs two points")
            if not isinstance(item.get("curve", 0), (int, float)):
                raise PageError("curve must be a number")
        elif kind == "curve":
            points = item.get("points")
            if not isinstance(points, list) or len(points) < 2 or not all(map(_is_point, points)):
                raise PageError("curve needs a list of at least two points")
    return items


def placeholder_writer(text: str) -> list[Stroke]:
    """Stand-in until a model is trained: one zigzag per word, not letters."""
    strokes, x = [], 0.0
    for word in text.split():
        count = 2 * len(word) + 1
        xs = x + np.linspace(0, 0.45 * len(word), count)
        ys = np.where(np.arange(count) % 2, -0.25, 0.25)
        strokes.append(Stroke(np.stack([xs, ys], axis=1)))
        x += 0.45 * len(word) + 0.4
    return strokes


def _place(strokes, x, y, size, scale) -> list[Stroke]:
    """Scale written strokes into the page with their top left at (x, y).

    Anything too wide for the page is shrunk to fit.
    """
    x0, y0, x1, _ = bounds(strokes)
    if x1 > x0 and (x1 - x0) * scale > size[0] - x - GAP:
        scale = max(size[0] - x - GAP, LINE_HEIGHT) / (x1 - x0)
    return translate_scale(strokes, x - x0 * scale, y - y0 * scale, scale)


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _edge_point(rect, toward) -> np.ndarray:
    """Where a ray from the rectangle's centre toward a point leaves it."""
    center = np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2])
    half = np.array([(rect[2] - rect[0]) / 2 + GAP, (rect[3] - rect[1]) / 2 + GAP])
    delta = np.asarray(toward, float) - center
    reach = np.max(np.abs(delta) / half)
    return center if reach == 0 else center + delta / max(reach, 1.0)


def render_page(
    page: dict,
    writer: TextWriter = placeholder_writer,
    size: tuple[int, int] = PAGE_SIZE,
    seed: int | None = None,
    library: SymbolLibrary | None = None,
    presser: Presser | None = None,
) -> list[Stroke]:
    """Strokes in page pixels. Text and math that collide are moved down.

    Math symbols come from ``library``, then ``writer``, then built-in shapes.
    ``presser`` is applied to text and math, not to drawn shapes.
    """
    items = validate_page(page)
    rng = np.random.default_rng(seed)
    scale = np.array(size, dtype=np.float64)
    output: list[Stroke] = []
    rects: dict[str, tuple] = {}
    taken: list[tuple] = []

    for item in sorted((i for i in items if i["type"] in _WRITTEN), key=lambda i: i["at"][1]):
        x, y = np.array(item["at"]) * scale
        words = item[_WRITTEN[item["type"]]]
        if item["type"] == "text":
            strokes, unit = writer(words), LINE_HEIGHT
        else:
            # The zigzag stand-in must not take the place of letters in math.
            letters = None if writer is placeholder_writer else writer
            strokes, unit = layout_math(words, rng, library, letters), MATH_EM
        if not strokes:
            continue
        if presser:
            strokes = presser(strokes, LINE_HEIGHT / unit)
        strokes = _place(strokes, x, y, size, unit)
        rect = bounds(strokes)
        while hit := next((other for other in taken if _overlap(rect, other)), None):
            shift = hit[3] - rect[1] + GAP
            strokes = translate_scale(strokes, dy=shift)
            rect = bounds(strokes)
        if rect[3] > size[1]:
            warnings.warn(f"{item['type']} runs off the bottom of the page: {words[:40]!r}", stacklevel=2)
        taken.append(rect)
        if "id" in item:
            rects[item["id"]] = rect
        output.extend(strokes)

    for item in items:
        kind = item["type"]
        if kind in _ENCLOSING:
            if "around" in item:
                r = rects.get(item["around"])
                if r is None:
                    continue
            else:
                a, b = np.array(item["from"]) * scale, np.array(item["to"]) * scale
                r = (*np.minimum(a, b), *np.maximum(a, b))
            if kind == "box":
                output += shapes.box(r[0] - GAP, r[1] - GAP, r[2] + GAP, r[3] + GAP, rng)
            elif kind == "circle":
                center = ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
                output += shapes.ellipse(center, (r[2] - r[0]) * 0.72 + GAP, (r[3] - r[1]) * 0.72 + GAP, rng)
            else:
                output += shapes.cross_out(*r, rng)
        elif kind in _CONNECTING:
            ends = []
            for value in (item["from"], item["to"]):
                if isinstance(value, str):
                    ends.append(rects.get(value))
                else:
                    ends.append(np.array(value) * scale)
            if any(e is None for e in ends):
                continue
            centres = [
                np.array([(e[0] + e[2]) / 2, (e[1] + e[3]) / 2]) if isinstance(e, tuple) else e
                for e in ends
            ]
            start, end = (
                _edge_point(e, centres[1 - i]) if isinstance(e, tuple) else e
                for i, e in enumerate(ends)
            )
            if kind == "line":
                output += shapes.line(start, end, rng)
            elif kind == "arrow":
                output += shapes.arrow(start, end, rng, curve=item.get("curve", 0.0))
            else:
                output += shapes.axes(start[0], min(start[1], end[1]), end[0], max(start[1], end[1]), rng)
        elif kind == "curve":
            output.append(shapes.wobble(np.array(item["points"]) * scale, rng))
    return output
