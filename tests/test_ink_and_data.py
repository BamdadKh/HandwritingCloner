import io
import json
import zipfile

import numpy as np
import pytest
from rmscene import scene_items as si
from rmscene import write_blocks
from rmscene.crdt_sequence import CrdtSequenceItem
from rmscene.scene_stream import SceneLineItemBlock, simple_text_document
from rmscene.tagged_block_common import CrdtId

from handwriting.data import iamondb
from handwriting.data.calibration import SENTENCES, write_sheets
from handwriting.data.lines import match_lines, split_lines
from handwriting.data.samples import load_samples, make_sample, save_samples
from handwriting.ink.offsets import from_offsets, normalize_line, to_offsets
from handwriting.ink.rm import read_notebook, read_page
from handwriting.ink.stroke import Stroke, resample


def squiggle(x, y, width=40, height=20):
    t = np.linspace(0, 1, 30)
    return Stroke(np.stack([x + width * t, y + height * np.sin(6 * t) / 2], axis=1))


def test_resample_spaces_points_evenly_and_keeps_ends():
    stroke = Stroke([(0, 0), (1, 0), (10, 0)], pressure=[0, 1, 1])
    result = resample(stroke, 2.0)
    assert np.allclose(np.diff(result.xy[:, 0]), 2.0)
    assert result.xy[-1, 0] == 10 and len(result.pressure) == len(result)


def test_offsets_round_trip():
    strokes = [Stroke([(0, 0), (1, 1)]), Stroke([(3, 0), (4, 2), (5, 2)])]
    back = from_offsets(to_offsets(strokes))
    assert [len(s) for s in back] == [2, 3]
    assert np.allclose(back[1].xy, strokes[1].xy)


def test_normalized_lines_do_not_depend_on_scale_or_position():
    small = [squiggle(0, 0), squiggle(60, 0)]
    big = [Stroke(s.xy * 7 + (500, 900)) for s in small]
    assert np.allclose(to_offsets(normalize_line(small)), to_offsets(normalize_line(big)), atol=1e-4)


def test_split_lines_attaches_late_dots_to_their_line():
    first = [squiggle(0, 100), squiggle(60, 100)]
    second = [squiggle(0, 200), squiggle(60, 200)]
    dot = Stroke([(20, 82), (21, 83)])  # added after the second line was written
    lines = split_lines(first + second + [dot])
    assert [len(line) for line in lines] == [3, 2]
    assert lines[0][-1] is dot


def test_match_lines_refuses_a_wrong_count():
    with pytest.raises(ValueError, match="expected 2"):
        match_lines([squiggle(0, 0)], ["a", "b"])


def test_samples_survive_saving(tmp_path):
    stroke = squiggle(0, 0)
    n = len(stroke)
    full = Stroke(stroke.xy, np.full(n, 100), np.full(n, 8), np.full(n, 3))
    save_samples([make_sample([full], "hi"), make_sample([stroke], "yo")], tmp_path / "s.jsonl")
    first, second = load_samples(tmp_path / "s.jsonl")
    assert first.text == "hi" and len(first.channels) == len(first.offsets)
    assert second.channels is None


def rm_bytes(tools):
    """A synthetic version 6 page with one line per tool."""
    blocks = list(simple_text_document(""))
    for i, tool in enumerate(tools):
        points = [si.Point(x, 10 * i, 5, 0, 8, 120) for x in (0.0, 10.0)]
        line = si.Line(si.PenColor.BLACK, tool, points, 1.0, 0.0)
        item = CrdtSequenceItem(CrdtId(1, 100 + i), CrdtId(0, 0), CrdtId(0, 0), 0, line)
        blocks.append(SceneLineItemBlock(parent_id=CrdtId(0, 11), item=item))
    buffer = io.BytesIO()
    write_blocks(buffer, blocks)
    return buffer.getvalue()


def test_read_page_skips_erasers_and_highlighters():
    data = rm_bytes([si.Pen.FINELINER_2, si.Pen.ERASER, si.Pen.HIGHLIGHTER_2])
    strokes = read_page(io.BytesIO(data))
    assert len(strokes) == 1
    assert strokes[0].xy[-1].tolist() == [10.0, 0.0]
    assert strokes[0].pressure.tolist() == [120, 120]


def test_read_notebook_follows_page_order(tmp_path):
    path = tmp_path / "n.rmdoc"
    content = {"cPages": {"pages": [{"id": "b"}, {"id": "blank"}, {"id": "a"}]}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("doc.content", json.dumps(content))
        archive.writestr("doc/a.rm", rm_bytes([si.Pen.FINELINER_2]))
        archive.writestr("doc/b.rm", rm_bytes([si.Pen.FINELINER_2] * 2))
    assert [len(page) for page in read_notebook(path)] == [2, 0, 1]


def test_iam_loader_reads_the_expected_layout(tmp_path):
    text_dir = tmp_path / "ascii" / "a01" / "a01-000"
    stroke_dir = tmp_path / "lineStrokes" / "a01" / "a01-000"
    text_dir.mkdir(parents=True)
    stroke_dir.mkdir(parents=True)
    (text_dir / "a01-000u.txt").write_text("OCR:\n\nwrong\n\nCSR:\n\nA move\nto stop\n")
    xml = '<S><StrokeSet><Stroke><Point x="1" y="2"/><Point x="30" y="40"/></Stroke></StrokeSet></S>'
    (stroke_dir / "a01-000u-02.xml").write_text(xml)
    samples = iamondb.load(tmp_path)
    assert [s.text for s in samples] == ["to stop"]


def test_calibration_sheets_are_written(tmp_path):
    assert len(set(SENTENCES)) == len(SENTENCES)
    paths = write_sheets(tmp_path)
    assert len(paths) == 3 and all(p.stat().st_size > 1000 for p in paths)
