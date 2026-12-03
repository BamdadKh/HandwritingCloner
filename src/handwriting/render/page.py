"""The page description format and its renderer.

Positions are fractions of page width and height, from the top left. Items:

- ``text``: ``at``, ``text``
- ``math``: ``at``, ``latex`` (drawn as a placeholder for now)
- ``box``, ``circle``, ``cross_out``: ``around`` (an item id) or ``from``/``to``
- ``line``, ``arrow``: ``from``, ``to`` (point or item id), arrow ``curve``
- ``axes``: ``from``, ``to``
- ``curve``: ``points``
"""

from collections.abc import Callable

import numpy as np

from ..ink.stroke import Stroke, bounds, translate_scale
from . import shapes

PAGE_SIZE = (1404, 1872)
LINE_HEIGHT = 48.0
GAP = 12.0

_WRITTEN = {"text": "text", "math": "latex"}
_ENCLOSING = {"box", "circle", "cross_out"}
_CONNECTING = {"line", "arrow", "axes"}

# Takes a string and returns strokes for one line, about 1 unit tall.
TextWriter = Callable[[str], list[Stroke]]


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
            if not _is_point(item.get("at")):
                raise PageError(f"{item['type']} needs 'at' as [x, y]")
            written.add(item.get("id"))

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


def _place(strokes, x, y, size) -> list[Stroke]:
    """Scale written strokes into the page with their top left at (x, y)."""
    x0, y0, x1, _ = bounds(strokes)
    scale = LINE_HEIGHT
    if (x1 - x0) * scale > size[0] - x - GAP:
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
) -> list[Stroke]:
    """Strokes in page pixels. Text and math that collide are moved down."""
    items = validate_page(page)
    rng = np.random.default_rng(seed)
    scale = np.array(size, dtype=np.float64)
    output: list[Stroke] = []
    rects: dict[str, tuple] = {}
    taken: list[tuple] = []

    for item in sorted((i for i in items if i["type"] in _WRITTEN), key=lambda i: i["at"][1]):
        x, y = np.array(item["at"]) * scale
        words = item[_WRITTEN[item["type"]]]
        strokes = (writer if item["type"] == "text" else placeholder_writer)(words)
        if not strokes:
            continue
        strokes = _place(strokes, x, y, size)
        rect = bounds(strokes)
        while hit := next((other for other in taken if _overlap(rect, other)), None):
            shift = hit[3] - rect[1] + GAP
            strokes = translate_scale(strokes, dy=shift)
            rect = bounds(strokes)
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
