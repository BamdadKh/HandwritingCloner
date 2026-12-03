import io
import json
import zipfile

import numpy as np
import pytest
from rmscene import read_blocks, read_tree
from rmscene import scene_items as si
from rmscene.scene_stream import (
    AuthorIdsBlock,
    MigrationInfoBlock,
    PageInfoBlock,
    SceneGroupItemBlock,
    SceneLineItemBlock,
    SceneTreeBlock,
    TreeNodeBlock,
    UnreadableBlock,
    build_tree,
)
from rmscene.scene_tree import SceneTree
from rmscene.tagged_block_common import CrdtId

from handwriting.ink import rm_write
from handwriting.ink.rm import read_notebook, read_page
from handwriting.ink.rm_write import write_notebook, write_page
from handwriting.ink.stroke import Stroke


def line_at(y, count=5):
    return Stroke(np.stack([np.linspace(100, 200, count), np.full(count, y)], axis=1))


def page_bytes(strokes):
    buffer = io.BytesIO()
    write_page(strokes, buffer)
    return buffer.getvalue()


def read_back(strokes):
    return read_page(io.BytesIO(page_bytes(strokes)))


def points_of(stroke):
    tree = read_tree(io.BytesIO(page_bytes([stroke])))
    return next(iter(tree.walk())).points


def test_coordinates_and_channels_survive(tmp_path):
    stroke = Stroke(
        [(0, 0), (702, 936.5), (1404, 1872)],
        pressure=[0, 0.5, 1],
        width=[4, 12.4, 300],
        speed=[0, 40, 5000],
    )
    path = tmp_path / "page.rm"
    write_page([stroke], path)
    (back,) = read_page(path)
    assert np.allclose(back.xy, [(-702, 0), (0, 936.5), (702, 1872)])
    assert back.pressure.tolist() == [0, 128, 255]
    assert back.width.tolist() == [4, 12, 300]
    assert back.speed.tolist() == [0, 40, 5000]


def test_missing_channels_get_defaults():
    (back,) = read_back([line_at(50)])
    assert set(back.pressure) == {128}
    assert set(back.width) == {rm_write.DEFAULT_WIDTH}
    assert set(back.speed) == {rm_write.DEFAULT_SPEED}


def test_direction_follows_the_stroke():
    # Right, then down, then left (y points down).
    points = points_of(Stroke([(0, 0), (10, 0), (10, 10), (0, 10)]))
    assert [p.direction for p in points] == [0, 64, 128, 128]
    assert points_of(Stroke([(3, 3)]))[0].direction == 0


def test_values_too_large_for_the_file_are_limited():
    stroke = Stroke([(0, 0), (1, 1)], pressure=[-0.2, 1.0005], width=[-3, 1e9], speed=[-1, 1e9])
    (back,) = read_back([stroke])
    assert back.pressure.tolist() == [0, 255]
    assert back.width.tolist() == [0, 65535]
    assert back.speed.tolist() == [0, 65535]


@pytest.mark.parametrize(
    "stroke",
    [
        Stroke([(0, 0)], pressure=[120]),
        Stroke([(np.nan, 0)]),
        Stroke([(0, 0)], width=[np.inf]),
    ],
)
def test_unusable_values_are_refused_without_writing(tmp_path, stroke):
    with pytest.raises(ValueError):
        write_page([stroke], tmp_path / "bad.rm")
    assert not (tmp_path / "bad.rm").exists()


def test_stroke_order_is_preserved_and_empty_strokes_dropped():
    strokes = [line_at(y) for y in range(300)]
    strokes.insert(3, Stroke(np.zeros((0, 2))))
    back = read_back(strokes)
    assert [s.xy[0, 1] for s in back] == list(range(300))


def test_order_comes_from_the_ids_not_the_block_order():
    blocks = list(read_blocks(io.BytesIO(page_bytes([line_at(y) for y in range(150)]))))
    lines = [b for b in blocks if isinstance(b, SceneLineItemBlock)]
    others = [b for b in blocks if not isinstance(b, SceneLineItemBlock)]
    assert lines[0].item.left_id == CrdtId(0, 0)
    assert [b.item.left_id for b in lines[1:]] == [b.item.item_id for b in lines[:-1]]
    tree = SceneTree()
    build_tree(tree, others + lines[::-1])
    assert [line.points[0].y for line in tree.walk()] == list(range(150))


def test_blocks_and_tree_are_as_expected(caplog):
    data = page_bytes([line_at(10), line_at(20)])
    blocks = list(read_blocks(io.BytesIO(data)))
    assert [type(b) for b in blocks] == [
        AuthorIdsBlock,
        MigrationInfoBlock,
        PageInfoBlock,
        SceneTreeBlock,
        TreeNodeBlock,
        TreeNodeBlock,
        SceneGroupItemBlock,
        SceneLineItemBlock,
        SceneLineItemBlock,
    ]
    assert not any(isinstance(b, UnreadableBlock) or b.extra_data for b in blocks)
    assert not caplog.records

    tree = read_tree(io.BytesIO(data))
    (layer,) = tree.root.children.values()
    assert layer.label.value == "Layer 1" and layer.visible.value
    first, second = layer.children.values()
    assert first.tool == si.Pen.BALLPOINT_2 and first.color == si.PenColor.BLACK
    assert first.thickness_scale == rm_write.THICKNESS_SCALE
    assert second.points[0].y == 20


def test_empty_page_can_be_read():
    assert read_back([]) == []


def test_notebook_keeps_pages_in_order(tmp_path):
    path = tmp_path / "answers.rmdoc"
    # More than 25 pages, so the page sort keys have to grow.
    pages = [[line_at(number)] for number in range(60)]
    pages[1] = []
    write_notebook(pages, path)

    back = read_notebook(path)
    assert [page[0].xy[0, 1] if page else None for page in back] == [0, None, *range(2, 60)]

    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        (content_name,) = [n for n in names if n.endswith(".content")]
        document = content_name.removesuffix(".content")
        content = json.loads(archive.read(content_name))
        metadata = json.loads(archive.read(f"{document}.metadata"))
        ids = [p["id"] for p in content["cPages"]["pages"]]
        assert sorted(n for n in names if n.endswith(".rm")) == sorted(f"{document}/{i}.rm" for i in ids)
        first = next(iter(read_blocks(io.BytesIO(archive.read(f"{document}/{ids[0]}.rm")))))
    indices = [p["idx"]["value"] for p in content["cPages"]["pages"]]
    assert indices == sorted(indices) and len(set(indices)) == 60
    assert content["fileType"] == "notebook" and content["pageCount"] == 60
    assert content["cPages"]["uuids"][0]["first"] == str(first.author_uuids[1])
    assert metadata["visibleName"] == "answers" and metadata["type"] == "DocumentType"


def test_notebook_name_can_be_given_and_pages_are_needed(tmp_path):
    path = tmp_path / "n.rmdoc"
    write_notebook([[line_at(1)]], path, name="Problem 3")
    with zipfile.ZipFile(path) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".metadata")]
        assert json.loads(archive.read(name))["visibleName"] == "Problem 3"
    with pytest.raises(ValueError):
        write_notebook([], tmp_path / "none.rmdoc")
