"""Cutting written symbol sheets into a :class:`~handwriting.maths.library.SymbolLibrary`.

How tablet coordinates line up with an annotated PDF is not yet known. The
default assumes sheet pixels, with x either from the left edge or, as in
``.rm`` notebooks, from the middle of the page.
"""

from ..ink.stroke import Stroke, bounds, translate_scale
from ..maths.library import SymbolLibrary
from .calibration import PAGE, SYMBOL_COLUMNS, SYMBOL_ROWS, grid_cell, symbol_labels


def guess_x_offset(pages: list[list[Stroke]]) -> float:
    """Half the page width if any ink has negative x, which means x is centred."""
    centred = any(bounds([s])[0] < 0 for page in pages for s in page if len(s))
    return PAGE[0] / 2 if centred else 0.0


def split_cells(strokes: list[Stroke], page_number: int) -> tuple[list[tuple[str, list[Stroke]]], int]:
    """(symbol, strokes) for each written box of one sheet, in sheet pixels.

    ``page_number`` counts symbol sheets from 1. A stroke belongs to the box
    holding the centre of its bounds. Also returns how many strokes fell
    outside every box. Boxes left empty are skipped.
    """
    per_page = SYMBOL_COLUMNS * SYMBOL_ROWS
    labels = symbol_labels()[(page_number - 1) * per_page : page_number * per_page]
    cells = [grid_cell(i, SYMBOL_COLUMNS, SYMBOL_ROWS) for i in range(len(labels))]
    inside: list[list[Stroke]] = [[] for _ in labels]
    outside = 0
    for stroke in strokes:
        if not len(stroke):
            continue
        x0, y0, x1, y1 = bounds([stroke])
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        for i, (left, top, right, bottom) in enumerate(cells):
            if left <= x < right and top <= y < bottom:
                inside[i].append(stroke)
                break
        else:
            outside += 1
    return [(label, found) for label, found in zip(labels, inside) if found], outside


def import_symbols(
    pages: list[list[Stroke]],
    first_page: int = 1,
    x_offset: float | None = None,
    scale: float = 1.0,
    log=print,
) -> SymbolLibrary:
    """Build a library from sheet pages. Page coordinates are scaled, then shifted."""
    if first_page < 1:
        raise ValueError("sheet pages are numbered from 1")
    if x_offset is None:
        x_offset = guess_x_offset(pages)
    library = SymbolLibrary()
    for number, strokes in enumerate(pages, start=first_page):
        moved = translate_scale(strokes, dx=x_offset, scale=scale)
        found, outside = split_cells(moved, number)
        for symbol, written in found:
            library.add(symbol, written)
        if outside:
            log(f"sheet {number}: {outside} strokes outside the boxes were ignored")
    return library
