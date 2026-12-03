"""Reading reMarkable version 6 ``.rm`` pages and ``.rmdoc`` notebooks."""

import io
import json
import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np
from rmscene import read_tree
from rmscene.scene_items import Line, Pen

from .stroke import Stroke

_ERASERS = {Pen.ERASER, Pen.ERASER_AREA}


def read_page(source: str | Path | BinaryIO) -> list[Stroke]:
    """Strokes of one page, in the order rmscene yields them.

    Coordinates are the tablet's own. Eraser and highlighter strokes are left
    out. Not yet checked against files from a real tablet.
    """
    if isinstance(source, (str, Path)):
        with open(source, "rb") as handle:
            return read_page(handle)
    strokes = []
    for item in read_tree(source).walk():
        if not isinstance(item, Line) or not item.points:
            continue
        if item.tool in _ERASERS or Pen.is_highlighter(item.tool):
            continue
        points = item.points
        strokes.append(
            Stroke(
                np.array([(p.x, p.y) for p in points]),
                pressure=np.array([p.pressure for p in points]),
                width=np.array([p.width for p in points]),
                speed=np.array([p.speed for p in points]),
            )
        )
    return strokes


def read_notebook(path: str | Path) -> list[list[Stroke]]:
    """Strokes for every page of an ``.rmdoc`` zip, in notebook order."""
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".rm")]
        by_page = {Path(n).stem: n for n in names}
        order = []
        for name in archive.namelist():
            if name.endswith(".content"):
                order = _page_order(json.loads(archive.read(name)))
                break
        # Pages with no ink have no .rm file; keep them as empty pages.
        if order:
            return [
                read_page(io.BytesIO(archive.read(by_page[page]))) if page in by_page else []
                for page in order
            ]
        return [read_page(io.BytesIO(archive.read(n))) for n in sorted(names)]


def _page_order(content: dict) -> list[str]:
    pages = content.get("cPages", {}).get("pages")
    if pages:
        return [p["id"] for p in pages if "deleted" not in p]
    return list(content.get("pages") or [])
