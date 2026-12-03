import json
from pathlib import Path

import numpy as np
import pytest

from handwriting.ink.stroke import bounds
from handwriting.render.page import PAGE_SIZE, PageError, render_page, validate_page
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
