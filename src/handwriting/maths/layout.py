"""TeX-style layout of a parsed expression into strokes.

Units are ems, y points down, the baseline of the expression is y = 0 and its
leftmost ink is at x = 0. Multiply by a pixel size to draw it.

Size of 1 em: capitals and digits are 0.70 em tall, small letters 0.45 em, and
descenders reach 0.22 em below the baseline, so ascender to descender is just
under 1 em. An em equal to the page's 48 px line height therefore matches text;
about 60 px gives comfortably larger math.
"""

from dataclasses import dataclass, field

import numpy as np

from ..ink.stroke import Stroke, bounds, translate_scale
from .library import SymbolLibrary
from .parse import Accent, Delim, Frac, MathError, Matrix, Row, Scripts, Space, Sqrt, Sym, Text, parse
from .symbols import WORD_SPACE, jitter_line, symbol_strokes, word_strokes

AXIS = 0.25  # height of the math axis: fraction bars, minus signs, centres of brackets
CAP = 0.70
SCRIPT = 0.7
MIN_SIZE = 0.5
BEARING = 0.09  # gap between any two neighbours
THIN, MEDIUM, THICK = 0.14, 0.18, 0.25

LIMIT_OPERATORS = {"∑", "∏"}
LIMIT_FUNCTIONS = {"lim", "max", "min", "sup", "inf", "det", "gcd"}
_RAISED = {"′", "°"}  # already drawn high, so not raised again as a superscript


@dataclass
class _Box:
    """Strokes with the pen starting at x = 0 on the baseline, y = 0."""

    strokes: list = field(default_factory=list)
    width: float = 0.0
    ascent: float = 0.0  # ink above the baseline
    descent: float = 0.0  # ink below it

    def at(self, x: float, y: float = 0.0) -> list[Stroke]:
        return translate_scale(self.strokes, x, y)


def _box(strokes: list[Stroke], width: float | None = None) -> _Box:
    if not strokes:
        return _Box(width=width or 0.0)
    _, top, right, bottom = bounds(strokes)
    return _Box(strokes, right if width is None else width, -top, bottom)


def _kind(node) -> str | None:
    """The spacing class of a node; None for things that spacing looks past."""
    if isinstance(node, Sym):
        return None if node.text == "~" else node.kind
    if isinstance(node, Scripts):
        return _kind(node.base) or "ord"
    if isinstance(node, (Frac, Delim, Matrix, Sqrt)):
        return "inner"
    if isinstance(node, Space) or (isinstance(node, Row) and not node.items):
        return None
    return "ord"


def _kinds(items: list, lead: str | None) -> list[str | None]:
    """Spacing classes, with signs that have nothing to join made ordinary."""
    kinds = [_kind(item) for item in items]
    real = [i for i, kind in enumerate(kinds) if kind is not None]
    previous = lead
    for i in real:
        if kinds[i] == "op" and previous in (None, "op", "rel", "punct", "open", "big", "func"):
            kinds[i] = "ord"
        previous = kinds[i]
    for i, following in zip(real, real[1:] + [None]):
        if kinds[i] == "op" and (following is None or kinds[following] in ("rel", "close", "punct")):
            kinds[i] = "ord"
    return kinds


def _gap(left: str, right: str) -> float:
    """Extra space between two neighbours, on top of the bearing."""
    if left == "open" or right in ("close", "punct"):
        return 0.0
    if "rel" in (left, right):
        return 0.0 if left == right else THICK
    if "op" in (left, right):
        return MEDIUM
    if left == "func" and right == "open":
        return 0.0
    if left in ("punct", "func", "big") or right in ("func", "big"):
        return THIN
    if "inner" in (left, right):
        return 0.04
    return 0.0


def _takes_limits(node) -> bool:
    if not isinstance(node, Sym):
        return False
    return (node.kind == "big" and node.text in LIMIT_OPERATORS) or (
        node.kind == "func" and node.text in LIMIT_FUNCTIONS
    )


def _tidy(items: list) -> list:
    """Undo two quirks of attaching scripts to the item just before them.

    ``\\sum\\limits_i`` parses with the script on an empty group after the sum,
    and ``x'^2`` with the 2 on the prime alone.
    """
    output = []
    for item in items:
        if isinstance(item, Scripts) and output:
            if item.base == Row([]) and (_takes_limits(output[-1]) or getattr(output[-1], "kind", "") == "big"):
                item = Scripts(output.pop(), item.sup, item.sub)
            elif isinstance(item.base, Sym) and item.base.text == "′":
                item = Scripts(Row([output.pop(), item.base]), item.sup, item.sub)
        output.append(item)
    return output


def _raised_only(node) -> bool:
    if isinstance(node, Row):
        return bool(node.items) and all(_raised_only(item) for item in node.items)
    return isinstance(node, Sym) and node.text in _RAISED


class _Layout:
    def __init__(self, rng, library, writer):
        self.rng, self.library, self.writer = rng, library, writer

    def box(self, node, size: float, nested: bool = False, lead: str | None = None) -> _Box:
        """``nested`` is set inside fractions; ``lead`` is the kind assumed before a row."""
        if isinstance(node, Row):
            return self.row(node.items, size, nested, lead)
        if isinstance(node, Sym):
            return self.symbol(node, size)
        if isinstance(node, Scripts):
            return self.scripts(node, size, nested)
        if isinstance(node, Frac):
            return self.fraction(node, size, nested)
        if isinstance(node, Sqrt):
            return self.root(node, size, nested)
        if isinstance(node, Delim):
            body = self.box(node.body, size, nested)
            return self.enclose(node.left, body, node.right, size)
        if isinstance(node, Matrix):
            return self.matrix(node, size, nested)
        if isinstance(node, Text):
            return self.text(node.text, size)
        if isinstance(node, Space):
            return _Box(width=node.width * size)
        if isinstance(node, Accent):
            return self.accent(node, size, nested)
        raise MathError(f"cannot lay out {node!r}")

    def line(self, points, size) -> Stroke:
        return jitter_line(points, self.rng, size)

    def symbol(self, node: Sym, size: float) -> _Box:
        if not node.text:
            return _Box()
        if node.text == "~":
            return _Box(width=WORD_SPACE * size)
        if node.kind == "func":
            strokes = word_strokes(node.text, self.rng, self.library, self.writer)
        else:
            strokes = symbol_strokes(node.text, self.rng, self.library, self.writer)
        return _box(translate_scale(strokes, scale=size))

    def text(self, text: str, size: float) -> _Box:
        word = text.strip()
        if not word:
            return _Box(width=len(text) * WORD_SPACE * size)
        before = (len(text) - len(text.lstrip())) * WORD_SPACE * size
        after = (len(text) - len(text.rstrip())) * WORD_SPACE * size
        inner = _box(translate_scale(word_strokes(word, self.rng, self.library, self.writer), scale=size))
        return _Box(inner.at(before), before + inner.width + after, inner.ascent, inner.descent)

    def row(self, items: list, size: float, nested: bool, lead: str | None = None) -> _Box:
        items = _tidy(items)
        strokes, x = [], 0.0
        previous, started = lead, False
        for item, kind in zip(items, _kinds(items, lead)):
            part = self.box(item, size, nested)
            if kind is not None:
                gap = 0.0
                if previous is not None:
                    gap = _gap(previous, kind) * (size if size >= 1 else size / 2)
                if started:
                    gap += BEARING * size
                x += gap
                previous, started = kind, True
            strokes += part.at(x)
            x += part.width
        return _box(strokes, x)

    def scripts(self, node: Scripts, size: float, nested: bool) -> _Box:
        small = max(size * SCRIPT, min(size, MIN_SIZE))
        base = self.box(node.base, size, nested)
        sup = sub = None
        if node.sub is not None:
            sub = self.box(node.sub, small, nested)
        if node.sup is not None:
            if _raised_only(node.sup):
                return self.primes(base, node, sub, size)
            sup = self.box(node.sup, small, nested)
        if _takes_limits(node.base):
            return self.limits(base, sup, sub, size)

        integral = isinstance(node.base, Sym) and node.base.kind == "big"
        strokes = list(base.strokes)
        width = base.width
        up = down = 0.0
        if sup is not None:
            if integral:
                up = base.ascent - 0.7 * sup.ascent
            else:
                up = max(0.40 * size, base.ascent - 0.28 * size, sup.descent + 0.15 * size)
        if sub is not None:
            if integral:
                down = base.descent
            else:
                down = max(0.18 * size, base.descent - 0.05 * size, sub.ascent - 0.34 * size)
        if sup is not None and sub is not None:
            clearance = (down - sub.ascent) - (sup.descent - up)
            down += max(0.08 * size - clearance, 0.0)
        if sup is not None:
            x = base.width + 0.04 * size
            strokes += sup.at(x, -up)
            width = max(width, x + sup.width)
        if sub is not None:
            # The foot of an integral sign leans left, so its limit tucks in.
            x = base.width + (-0.08 if integral else 0.03) * size
            strokes += sub.at(x, down)
            width = max(width, x + sub.width)
        return _box(strokes, width)

    def primes(self, base: _Box, node: Scripts, sub: _Box | None, size: float) -> _Box:
        mark = self.box(node.sup, size)
        x = base.width + 0.04 * size
        strokes = base.strokes + mark.at(x, -max(base.ascent - CAP * size, 0.0))
        width = x + mark.width
        if sub is not None:
            strokes += sub.at(base.width + 0.03 * size, max(0.18 * size, sub.ascent - 0.34 * size))
            width = max(width, base.width + sub.width)
        return _box(strokes, width)

    def limits(self, base: _Box, sup: _Box | None, sub: _Box | None, size: float) -> _Box:
        gap = 0.1 * size
        width = max(part.width for part in (base, sup, sub) if part is not None)
        strokes = base.at((width - base.width) / 2)
        if sup is not None:
            strokes += sup.at((width - sup.width) / 2, -base.ascent - gap - sup.descent)
        if sub is not None:
            strokes += sub.at((width - sub.width) / 2, base.descent + gap + sub.ascent)
        return _box(strokes, width)

    def fraction(self, node: Frac, size: float, nested: bool) -> _Box:
        inner = size if not nested and size >= 1 else max(size * 0.8, min(size, MIN_SIZE))
        num, den = self.box(node.num, inner, True), self.box(node.den, inner, True)
        width = max(num.width, den.width) + 0.16 * size
        bar = -AXIS * size
        gap = 0.13 * size
        strokes = num.at((width - num.width) / 2, bar - gap - num.descent)
        strokes += den.at((width - den.width) / 2, bar + gap + den.ascent)
        tilt = self.rng.normal(0, 0.008 * size)
        strokes.append(self.line([(0, bar - tilt), (width, bar + tilt)], size))
        return _box(strokes, width)

    def root(self, node: Sqrt, size: float, nested: bool) -> _Box:
        body = self.box(node.body, size, nested)
        top = min(-body.ascent - 0.13 * size, -0.8 * size)
        bottom = max(body.descent + 0.03 * size, 0.04 * size)
        height = bottom - top
        head = 0.42 * size * min(1 + 0.15 * (height / size - 1), 1.6)
        tick = bottom - min(0.45 * height, 0.45 * size)

        index, start = None, 0.0
        if node.index is not None:
            index = self.box(node.index, max(size * 0.55, min(size, 0.45)), nested)
            start = max(index.width - 0.45 * head, 0.0)
        left = start + head + 0.08 * size
        end = left + body.width + 0.08 * size
        sign = [
            (start, tick),
            (start + 0.22 * head, tick - 0.07 * size),
            (start + 0.55 * head, bottom),
            (start + head, top),
            (end, top),
        ]
        strokes = [self.line(sign, size)] + body.at(left)
        if index is not None:
            x = max(start + 0.45 * head - index.width, 0.0)
            strokes += index.at(x, tick - 0.15 * size - index.descent)
        return _box(strokes, end)

    def bracket(self, symbol: str, top: float, bottom: float, size: float) -> _Box:
        """A bracket stretched to reach from ``top`` to ``bottom``."""
        glyph = symbol_strokes(symbol, self.rng, self.library)
        x0, y0, x1, y1 = bounds(glyph)
        height = bottom - top
        grow = min(1 + 0.2 * (height / (0.95 * size) - 1), 2.0)
        sx = size * grow
        sy = height / max(y1 - y0, 1e-9)
        return _box(
            [Stroke((s.xy - (x0, y0)) * (sx, sy) + (0, top), s.pressure, s.width, s.speed) for s in glyph],
            (x1 - x0) * sx,
        )

    def enclose(self, left: str, body: _Box, right: str, size: float) -> _Box:
        top = min(-0.75 * size, -body.ascent - 0.06 * size)
        bottom = max(0.2 * size, body.descent + 0.06 * size)
        strokes, x = [], 0.0
        if left:
            mark = self.bracket(left, top, bottom, size)
            strokes += mark.strokes
            x = mark.width + BEARING * size
        strokes += body.at(x)
        x += body.width
        if right:
            mark = self.bracket(right, top, bottom, size)
            x += BEARING * size
            strokes += mark.at(x)
            x += mark.width
        return _box(strokes, x)

    def matrix(self, node: Matrix, size: float, nested: bool) -> _Box:
        if not node.rows:
            return self.enclose(node.left, _Box(), node.right, size)
        aligned = node.align_left and not node.left  # "aligned", as opposed to "cases"
        columns = max(len(row) for row in node.rows)
        cells = [
            [self.box(cell, size, nested, "ord" if aligned and j % 2 else None) for j, cell in enumerate(row)]
            for row in node.rows
        ]
        widths = [max((row[j].width for row in cells if j < len(row)), default=0.0) for j in range(columns)]
        ascents = [max([0.7 * size] + [c.ascent for c in row]) for row in cells]
        descents = [max([0.2 * size] + [c.descent for c in row]) for row in cells]
        row_gap = (0.35 if aligned else 0.22) * size
        height = sum(ascents) + sum(descents) + row_gap * (len(cells) - 1)

        xs, x = [], 0.0
        for j, width in enumerate(widths):
            if j:
                if aligned:  # right and left halves of a pair touch
                    x += BEARING * size if j % 2 else 1.0 * size
                else:
                    x += 0.7 * size
            xs.append(x)
            x += width

        strokes = []
        y = -AXIS * size - height / 2
        for row, ascent, descent in zip(cells, ascents, descents):
            y += ascent
            for j, cell in enumerate(row):
                spare = widths[j] - cell.width
                if aligned:
                    shift = spare if j % 2 == 0 and columns > 1 else 0.0
                else:
                    shift = 0.0 if node.align_left else spare / 2
                strokes += cell.at(xs[j] + shift, y)
            y += descent + row_gap
        return self.enclose(node.left, _box(strokes, x), node.right, size)

    def accent(self, node: Accent, size: float, nested: bool) -> _Box:
        body = self.box(node.body, size, nested)
        middle = body.width / 2
        y = -body.ascent - 0.1 * size
        if node.kind == "bar":
            half = max(body.width, 0.25 * size) / 2
            marks = [[(middle - half, y), (middle + half, y)]]
        elif node.kind == "vec":
            half = max(body.width, 0.4 * size) / 2
            y -= 0.04 * size
            tip = (middle + half + 0.04 * size, y)
            barb = tip[0] - 0.13 * size
            marks = [[(middle - half, y), tip], [(barb, y - 0.08 * size), tip, (barb, y + 0.08 * size)]]
        else:
            half = min(max(0.4 * body.width, 0.14 * size), 0.6 * size)
            marks = [[(middle - half, y), (middle, y - 0.15 * size), (middle + half, y)]]
        strokes = body.strokes + [self.line(mark, size) for mark in marks]
        return _box(strokes, body.width)


def layout_math(
    latex_or_tree,
    rng: np.random.Generator,
    library: SymbolLibrary | None = None,
    writer=None,
) -> list[Stroke]:
    """Strokes for a LaTeX string or an already parsed tree, in em units.

    ``library`` holds the writer's symbol samples. ``writer`` is a
    ``render.page.TextWriter`` backed by a trained pen model, used for letters,
    digits, ``\\text`` and function names; leave it out when there is no model
    (the placeholder writer would turn every letter into a zigzag).

    Raises :class:`MathError` for unsupported LaTeX or a symbol with no glyph.
    """
    tree = parse(latex_or_tree) if isinstance(latex_or_tree, str) else latex_or_tree
    strokes = _Layout(rng, library, writer).box(tree, 1.0).strokes
    if not strokes:
        return []
    return translate_scale(strokes, dx=-bounds(strokes)[0])
