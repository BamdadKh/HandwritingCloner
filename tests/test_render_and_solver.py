import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from handwriting import solver
from handwriting.__main__ import main
from handwriting.ink.draw import save_fitted
from handwriting.ink.rm import read_notebook
from handwriting.ink.stroke import Stroke, bounds
from handwriting.render.page import LINE_HEIGHT, MATH_EM, PAGE_SIZE, PageError, render_page, validate_page
from handwriting.render.shapes import arrow
from handwriting.solver import Example, load_examples, pick_examples, solve

EXAMPLE_PAGE = Path(__file__).parents[1] / "examples" / "page.json"


def test_example_page_renders_inside_the_page():
    strokes = render_page(json.loads(EXAMPLE_PAGE.read_text(encoding="utf-8")), seed=1)
    x0, y0, x1, y1 = bounds(strokes)
    assert x0 >= 0 and y0 >= 0 and x1 <= PAGE_SIZE[0] and y1 <= PAGE_SIZE[1]


def test_overlapping_text_is_moved_apart():
    page = {"items": [{"type": "text", "at": [0.1, 0.1], "text": "one"}, {"type": "text", "at": [0.1, 0.1], "text": "two"}]}
    first, second = render_page(page)
    assert bounds([second])[1] > bounds([first])[3]


def test_arrow_head_meets_the_end():
    shaft, head = arrow((0, 0), (200, 0), np.random.default_rng(0), amount=0)
    assert np.allclose(shaft.xy[-1], (200, 0))
    assert np.min(np.linalg.norm(head.xy - (200, 0), axis=1)) < 4


@pytest.mark.parametrize(
    "item",
    [
        {"type": "spiral"},
        {"type": "text", "at": [0.1, 0.1], "text": ""},
        {"type": "box", "around": "nothing"},
        {"type": "arrow", "from": [0, 0]},
        {"type": "text", "at": [400, 20], "text": "pixels"},
        {"type": "curve", "points": [[0.1, 0.1]]},
    ],
)
def test_bad_items_are_rejected(item):
    with pytest.raises(PageError):
        validate_page({"items": [item]})


def test_examples_are_picked_by_topic_then_subject(tmp_path):
    records = [("math", "limits"), ("physics", "forces"), ("math", "integrals")]
    for i, (subject, topic) in enumerate(records):
        record = {"subject": subject, "topic": topic, "problem": "p", "solution": "s"}
        (tmp_path / f"{i}.json").write_text(json.dumps(record))
    picked = pick_examples(load_examples(tmp_path), "Math", "Integrals")
    assert [e.topic for e in picked] == ["integrals", "limits"]


def test_solve_retries_after_an_unusable_reply():
    good = {"items": [{"type": "text", "at": [0.1, 0.1], "text": "x = 2"}]}
    replies = iter(["no idea", "```json\n" + json.dumps(good) + "\n```"])
    prompts = []

    def run(prompt):
        prompts.append(prompt)
        return next(replies)

    page = solve("2x = 4", [Example("math", "algebra", "x+1=2", "x = 1")], run=run)
    assert page == good
    assert "x+1=2" in prompts[0] and "could not be used" in prompts[1]


def test_math_is_laid_out_and_pressure_reaches_text_and_math_only():
    page = {"items": [
        {"id": "m", "type": "math", "at": [0.1, 0.1], "latex": r"\frac{a}{b} = 1"},
        {"type": "text", "at": [0.1, 0.4], "text": "done"},
        {"type": "box", "around": "m"},
    ]}
    heights = []

    def presser(strokes, height):
        heights.append(height)
        return [Stroke(s.xy, np.ones(len(s))) for s in strokes]

    strokes = render_page(page, seed=1, presser=presser)
    assert heights == [LINE_HEIGHT / MATH_EM, 1.0]
    assert strokes[-1].pressure is None and all(s.pressure is not None for s in strokes[:-1])


def test_unreadable_math_is_rejected():
    with pytest.raises(PageError, match="unreadable math"):
        validate_page({"items": [{"type": "math", "at": [0.1, 0.1], "latex": r"\nosuchthing"}]})


def test_cli_renders_a_page_and_a_notebook(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITING_DATA", str(tmp_path))
    out, notebook = tmp_path / "page.png", tmp_path / "page.rmdoc"
    main(["render", str(EXAMPLE_PAGE), "--seed", "1", "--out", str(out), "--rmdoc", str(notebook)])
    assert out.stat().st_size > 1000 and len(read_notebook(notebook)[0]) > 10


def test_cli_does_not_write_out_a_wrong_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITING_DATA", str(tmp_path))
    wrong = {"items": [
        {"type": "math", "at": [0.1, 0.1], "latex": "2x = 4"},
        {"type": "math", "at": [0.1, 0.2], "latex": "x = 3"},
    ]}
    real = solver.solve
    monkeypatch.setattr(solver, "solve", lambda *args: real(*args, run=lambda prompt: json.dumps(wrong)))
    out = tmp_path / "answer.png"
    with pytest.raises(SystemExit, match="rejected page"):
        main(["solve", "2x = 4", "--subject", "math", "--out", str(out)])
    assert not out.exists()
    assert json.loads((tmp_path / "answer.rejected.json").read_text(encoding="utf-8")) == wrong


@pytest.mark.parametrize(
    "item",
    [
        {"type": "text", "at": [1.2, 0.1], "text": "off the page"},
        {"type": "math", "at": [0.1, 0.1], "latex": "+".join("x" * 300)},
        {"type": "math", "at": [0.1, 0.1], "latex": r"\begin{pmatrix}" + r"1 \\" * 40 + r"\end{pmatrix}"},
    ],
)
def test_content_that_cannot_fit_is_rejected(item):
    with pytest.raises(PageError):
        validate_page({"items": [item]})


def test_writing_below_the_page_warns():
    with pytest.warns(UserWarning, match="bottom"):
        render_page({"items": [{"type": "text", "at": [0.1, 1.0], "text": "low"}]})


@pytest.mark.parametrize(
    "arguments",
    [
        ["render", "missing.json"],
        ["render", str(EXAMPLE_PAGE), "--symbols", "missing.json"],
        ["render", str(EXAMPLE_PAGE), "--out", "no-extension"],
        ["redraw", "missing.rm"],
        ["solve", "x", "--subject", "math", "--pressure", "missing.pt"],
    ],
)
def test_cli_mistakes_give_a_message(arguments, tmp_path, monkeypatch):
    monkeypatch.setenv("HANDWRITING_DATA", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def never(*args):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(solver, "solve", never)
    with pytest.raises(SystemExit, match="^error: "):
        main(arguments)


def test_redrawing_a_lone_dot(tmp_path):
    save_fitted([Stroke([(5, 5)], width=np.array([8.0]))], tmp_path / "dot.png")
    assert 0 in np.asarray(Image.open(tmp_path / "dot.png"))
