import numpy as np
import pytest

from handwriting.__main__ import main
from handwriting.data.calibration import SYMBOL_COLUMNS, SYMBOL_ROWS, SYMBOLS, grid_cell
from handwriting.data.symbol_sheets import import_symbols, split_cells
from handwriting.ink.rm import read_notebook
from handwriting.ink.rm_write import write_notebook
from handwriting.ink.stroke import Stroke, bounds
from handwriting.maths.library import SymbolLibrary


def mark(index, dx=0.0):
    """A small stroke in the middle of one box."""
    x0, y0, x1, y1 = grid_cell(index, SYMBOL_COLUMNS, SYMBOL_ROWS)
    x, y = (x0 + x1) / 2 + dx, (y0 + y1) / 2
    return Stroke([(x - 10, y - 10), (x + 10, y + 10)])


def test_boxes_map_to_symbols_in_sheet_order():
    # Row 2 of the first sheet is "1"; the second sheet starts at the 13th symbol.
    found, outside = split_cells([mark(0), mark(1), mark(1, 8), mark(5)], 1)
    assert [(symbol, len(strokes)) for symbol, strokes in found] == [("0", 1), ("0", 2), ("1", 1)]
    assert outside == 0
    second, _ = split_cells([mark(0)], 2)
    assert second[0][0] == SYMBOLS[SYMBOL_ROWS]


def test_ink_outside_the_grid_is_counted():
    found, outside = split_cells([Stroke([(5, 5), (8, 8)])], 1)
    assert found == [] and outside == 1


def test_centred_tablet_coordinates_are_shifted():
    centred = [Stroke(mark(i).xy - (702, 0)) for i in (0, 4)]
    library = import_symbols([centred])
    assert len(library.variants["0"]) == 2
    assert np.isclose(bounds(library.variants["0"][0])[0], bounds([mark(0)])[0])


def test_library_survives_saving(tmp_path):
    library = import_symbols([[mark(0), mark(5)]])
    library.save(tmp_path / "symbols.json")
    loaded = SymbolLibrary.load(tmp_path / "symbols.json")
    assert "0" in loaded and "1" in loaded and "2" not in loaded
    assert np.allclose(loaded.pick("0", np.random.default_rng(0))[0].xy, mark(0).xy)
    assert loaded.pick("2", np.random.default_rng(0)) is None


def test_cli_imports_a_notebook_and_uses_it_in_a_page(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITING_DATA", str(tmp_path))
    sheet = tmp_path / "symbols.rmdoc"
    write_notebook([[mark(0), mark(5)]], sheet)
    main(["import-symbols", str(sheet)])
    assert set(SymbolLibrary.load(tmp_path / "symbols.json").variants) == {"0", "1"}
    page = tmp_path / "page.json"
    page.write_text('{"items": [{"type": "math", "at": [0.1, 0.1], "latex": "10"}]}', encoding="utf-8")
    main(["render", str(page), "--out", str(tmp_path / "page.png"), "--rmdoc", str(tmp_path / "out.rmdoc")])
    # Both digits come from the library, so each is one diagonal line and not a built-in shape.
    strokes = read_notebook(tmp_path / "out.rmdoc")[0]
    assert len(strokes) == 2
    for stroke in strokes:
        steps = np.diff(stroke.xy, axis=0)
        assert (steps[:, 0] > -0.5).all() and (steps[:, 1] > -0.5).all()
        assert (stroke.xy[-1] - stroke.xy[0] > 5).all()


def test_a_second_import_adds_to_the_library(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITING_DATA", str(tmp_path))
    first, second = tmp_path / "one.rmdoc", tmp_path / "two.rmdoc"
    write_notebook([[mark(0)]], first)
    write_notebook([[mark(0)]], second)
    main(["import-symbols", str(first)])
    main(["import-symbols", str(second), "--first-page", "2"])
    main(["import-symbols", str(first)])
    library = SymbolLibrary.load(tmp_path / "symbols.json")
    assert {symbol: len(v) for symbol, v in library.variants.items()} == {"0": 1, SYMBOLS[SYMBOL_ROWS]: 1}
    with pytest.raises(SystemExit, match="numbered from 1"):
        main(["import-symbols", str(first), "--first-page", "0"])
