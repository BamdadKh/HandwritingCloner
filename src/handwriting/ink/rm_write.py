"""Writing reMarkable version 6 ``.rm`` pages and ``.rmdoc`` notebooks.

Strokes are in page pixels (1404 x 1872, y down), with pressure from 0 to 1.
Width and speed are written as they are, in the file's own units. How a real
tablet shows the result has not been checked.
"""

import json
import time
import zipfile
from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

import numpy as np
from rmscene import scene_items as si
from rmscene import write_blocks
from rmscene.crdt_sequence import CrdtSequenceItem
from rmscene.scene_stream import (
    AuthorIdsBlock,
    Block,
    MigrationInfoBlock,
    PageInfoBlock,
    SceneGroupItemBlock,
    SceneLineItemBlock,
    SceneTreeBlock,
    TreeNodeBlock,
)
from rmscene.tagged_block_common import CrdtId, LwwValue

from .stroke import Stroke

# The tablet's x = 0 is taken to be the middle of the page.
X_OFFSET = 702.0

PEN = si.Pen.BALLPOINT_2
COLOR = si.PenColor.BLACK
THICKNESS_SCALE = 2.0

# Used for strokes that lack the channel.
DEFAULT_PRESSURE = 0.5  # 0 to 1
DEFAULT_WIDTH = 8  # file units, thought to be quarter pixels
DEFAULT_SPEED = 8  # file units

_NONE = CrdtId(0, 0)
_ROOT = CrdtId(0, 1)
_LAYER = CrdtId(0, 11)
_FIRST_LINE = 20  # line ids count up from here
_UINT16 = 65535


def _channel(values, default: float, count: int) -> np.ndarray:
    values = np.full(count, default) if values is None else values
    if not np.all(np.isfinite(values)):
        raise ValueError("stroke values must be finite")
    return values


def _whole(values: np.ndarray, top: int) -> list[int]:
    """Round and limit to what the file's unsigned integers can hold."""
    return np.clip(np.rint(values), 0, top).astype(int).tolist()


def _directions(xy: np.ndarray) -> np.ndarray:
    """Angle toward the next point, with a full turn as 255."""
    if len(xy) < 2:
        return np.zeros(len(xy))
    steps = np.diff(xy, axis=0)
    steps = np.concatenate([steps, steps[-1:]])
    angles = np.arctan2(steps[:, 1], steps[:, 0]) % (2 * np.pi)
    return angles * 255 / (2 * np.pi)


def _line(stroke: Stroke) -> si.Line:
    count = len(stroke)
    if not np.all(np.isfinite(stroke.xy)):
        raise ValueError("stroke values must be finite")
    pressure = _channel(stroke.pressure, DEFAULT_PRESSURE, count)
    if pressure.max() > 1.001:
        raise ValueError("pressure must be from 0 to 1 (read_page gives 0 to 255)")
    points = [
        si.Point(x, y, speed, direction, width, force)
        for (x, y), speed, direction, width, force in zip(
            (stroke.xy - (X_OFFSET, 0)).tolist(),
            _whole(_channel(stroke.speed, DEFAULT_SPEED, count), _UINT16),
            _whole(_directions(stroke.xy), 255),
            _whole(_channel(stroke.width, DEFAULT_WIDTH, count), _UINT16),
            _whole(pressure * 255, 255),
        )
    ]
    return si.Line(COLOR, PEN, points, THICKNESS_SCALE, 0.0)


def _blocks(strokes: list[Stroke], author: UUID) -> list[Block]:
    """One page with one layer, holding the strokes in writing order."""
    blocks = [
        AuthorIdsBlock(author_uuids={1: author}),
        MigrationInfoBlock(migration_id=CrdtId(1, 1), is_device=True),
        PageInfoBlock(loads_count=1, merges_count=0, text_chars_count=0, text_lines_count=0),
        SceneTreeBlock(tree_id=_LAYER, node_id=_NONE, is_update=True, parent_id=_ROOT),
        TreeNodeBlock(si.Group(node_id=_ROOT)),
        TreeNodeBlock(si.Group(node_id=_LAYER, label=LwwValue(CrdtId(0, 12), "Layer 1"))),
        SceneGroupItemBlock(
            parent_id=_ROOT,
            item=CrdtSequenceItem(CrdtId(0, 13), _NONE, _NONE, 0, _LAYER),
        ),
    ]
    left = _NONE
    for number, stroke in enumerate((s for s in strokes if len(s)), start=_FIRST_LINE):
        item_id = CrdtId(1, number)
        item = CrdtSequenceItem(item_id, left, _NONE, 0, _line(stroke))
        blocks.append(SceneLineItemBlock(parent_id=_LAYER, item=item))
        left = item_id
    return blocks


def write_page(strokes: list[Stroke], target: str | Path | BinaryIO, author: UUID | None = None) -> None:
    """Write one page as an ``.rm`` file. Empty strokes are left out."""
    # Built in memory first, so bad strokes leave no half-written file.
    buffer = BytesIO()
    write_blocks(buffer, _blocks(strokes, author or uuid4()))
    if isinstance(target, (str, Path)):
        Path(target).write_bytes(buffer.getvalue())
    else:
        target.write(buffer.getvalue())


def _page_index(number: int) -> str:
    """Sort key of a page: ba, bb, ... by, bza, bzb, ..."""
    return "b" + "z" * (number // 25) + chr(ord("a") + number % 25)


def _content(page_ids: list[str], author: UUID) -> dict:
    pages = [
        {
            "id": page_id,
            "idx": {"timestamp": "1:2", "value": _page_index(number)},
            "template": {"timestamp": "1:1", "value": "Blank"},
        }
        for number, page_id in enumerate(page_ids)
    ]
    return {
        "cPages": {
            "lastOpened": {"timestamp": "1:1", "value": page_ids[0]},
            "original": {"timestamp": "0:0", "value": -1},
            "pages": pages,
            "uuids": [{"first": str(author), "second": 1}],
        },
        "coverPageNumber": -1,
        "documentMetadata": {},
        "extraMetadata": {},
        "fileType": "notebook",
        "fontName": "",
        "formatVersion": 2,
        "lineHeight": -1,
        "orientation": "portrait",
        "pageCount": len(page_ids),
        "pageTags": [],
        "tags": [],
        "textAlignment": "justify",
        "textScale": 1,
        "zoomMode": "bestFit",
    }


def write_notebook(pages: list[list[Stroke]], path: str | Path, name: str | None = None) -> None:
    """Write pages as an ``.rmdoc`` zip, shown as ``name`` (default: the file name)."""
    if not pages:
        raise ValueError("a notebook needs at least one page")
    path = Path(path)
    document, author = str(uuid4()), uuid4()
    page_ids = [str(uuid4()) for _ in pages]
    now = str(int(time.time() * 1000))
    metadata = {
        "createdTime": now,
        "lastModified": now,
        "lastOpened": "0",
        "lastOpenedPage": 0,
        "parent": "",
        "pinned": False,
        "type": "DocumentType",
        "visibleName": path.stem if name is None else name,
    }
    files = {
        f"{document}.content": json.dumps(_content(page_ids, author), indent=4),
        f"{document}.metadata": json.dumps(metadata, indent=4),
    }
    for page_id, strokes in zip(page_ids, pages):
        buffer = BytesIO()
        write_page(strokes, buffer, author)
        files[f"{document}/{page_id}.rm"] = buffer.getvalue()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_name, data in files.items():
            archive.writestr(file_name, data)
