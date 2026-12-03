import numpy as np
import pytest

from handwriting.data.calibration import SYMBOLS
from handwriting.ink.stroke import Stroke, bounds
from handwriting.maths.layout import AXIS, layout_math
from handwriting.maths.library import SymbolLibrary
from handwriting.maths.parse import CHARACTERS, COMMANDS, DELIMITERS, FUNCTIONS, GREEK, MathError, Row, Sym, parse
from handwriting.maths.symbols import symbol_strokes, word_strokes


def rng(seed=0):
    return np.random.default_rng(seed)


def lay(latex, **kwargs):
    return layout_math(latex, rng(), **kwargs)


def tagged(latex, **tags):
    """Lay out with chosen symbols replaced by marked library samples.

    Each tag maps a symbol to itself; the strokes of that symbol are then found
    by the number of points on their pressure channel, which survives layout.
    Returns {name: bounds} and the strokes left over.
    """
    variants, marks = {}, {}
    for number, (name, symbol) in enumerate(tags.items(), start=1):
        box = symbol_strokes(symbol, rng())
        variants[symbol] = [[Stroke(s.xy, pressure=np.full(len(s), number)) for s in box]]
        marks[name] = number
    strokes = lay(latex, library=SymbolLibrary(variants))
    found = {
        name: bounds([s for s in strokes if s.pressure is not None and round(s.pressure[0]) == number])
        for name, number in marks.items()
    }
    return found, [s for s in strokes if s.pressure is None]


def height(box):
    return box[3] - box[1]


def centre_x(box):
    return (box[0] + box[2]) / 2


def emitted_symbols():
    characters = set(SYMBOLS) | set(GREEK.values())
    characters |= {text for text, _ in COMMANDS.values()} | {text for text, _ in CHARACTERS.values()}
    for token in DELIMITERS - {"."}:
        characters.add(parse(rf"\left{token} x \right.").items[0].left)
    return sorted(characters)


@pytest.mark.parametrize("symbol", emitted_symbols())
def test_every_symbol_has_a_glyph(symbol):
    strokes = symbol_strokes(symbol, rng())
    x0, y0, x1, y1 = bounds(strokes)
    assert x0 == pytest.approx(0) and np.isfinite([x1, y0, y1]).all()
    assert x1 < 1.2 and -1.2 < y0 < y1 < 0.7


def test_every_command_function_and_printable_character_lays_out():
    for name in [*GREEK, *COMMANDS, *FUNCTIONS]:
        assert lay("\\" + name)
    printable = "".join(chr(c) for c in range(33, 127) if chr(c) not in "\\{}")
    assert word_strokes(printable, rng())


def test_letter_classes():
    def extent(symbol):
        _, top, _, bottom = bounds(symbol_strokes(symbol, rng()))
        return top, bottom

    assert extent("x")[0] == pytest.approx(-0.45, abs=0.06)
    assert extent("A")[0] == pytest.approx(-0.70, abs=0.06)
    assert extent("y")[1] == pytest.approx(0.22, abs=0.06)
    assert extent("x")[1] == pytest.approx(0, abs=0.06)
    assert sum(extent("+")) / 2 == pytest.approx(-AXIS, abs=0.05)


def test_baseline_and_left_edge():
    x0, y0, _, y1 = bounds(lay(r"\quad x A"))
    assert x0 == pytest.approx(0)
    assert y0 < -0.6 and abs(y1) < 0.06


def test_superscript_and_subscript():
    found, _ = tagged("x^2_3", base="x", sup="2", sub="3")
    plain = bounds(symbol_strokes("2", rng()))
    assert found["sup"][0] > found["base"][2] and found["sub"][0] > found["base"][2]
    assert found["sup"][3] < found["base"][3] - 0.2
    assert found["sub"][3] > found["base"][3] + 0.05
    assert found["sup"][3] < found["sub"][1]
    assert height(found["sup"]) == pytest.approx(0.7 * height(plain), rel=0.15)


def test_fraction_has_numerator_above_bar_above_denominator():
    found, others = tagged(r"\frac{a+b}{c}", num="a", den="c")
    bar = bounds([max(others, key=lambda s: np.ptp(s.xy[:, 0]))])
    assert height(bar) < 0.06 and (bar[1] + bar[3]) / 2 == pytest.approx(-AXIS, abs=0.04)
    assert found["num"][3] < bar[1] and found["den"][1] > bar[3]
    assert bar[0] <= found["num"][0] and bar[2] >= found["den"][2]


@pytest.mark.parametrize("left, right", [("(", ")"), ("[", "]"), (r"\{", r"\}"), ("|", "|"), (r"\langle", r"\rangle")])
def test_brackets_cover_their_body(left, right):
    strokes = lay(rf"\left{left} \frac{{\frac{{a}}{{b}}}}{{c}} \right{right}")
    ordered = sorted(strokes, key=lambda s: s.xy[:, 0].mean())
    first, last, body = bounds(ordered[:1]), bounds(ordered[-1:]), bounds(ordered[1:-1])
    for bracket in (first, last):
        assert bracket[1] < body[1] + 0.03 and bracket[3] > body[3] - 0.03
    assert first[2] <= body[0] + 0.03 and last[0] >= body[2] - 0.03


def test_missing_delimiter_draws_nothing():
    assert len(lay(r"\left. x \right|")) == len(lay("x")) + 1


def test_root_covers_its_body_and_places_the_index():
    found, others = tagged(r"\sqrt[3]{x+y}", index="3", first="x", last="y")
    sign = bounds([max(others, key=lambda s: np.ptp(s.xy[:, 0]))])
    assert sign[1] < found["first"][1] and sign[2] >= found["last"][2]
    assert sign[0] < found["first"][0]
    assert found["index"][2] < found["first"][0] and found["index"][3] < sign[3] - 0.2


@pytest.mark.parametrize("operator, symbol", [(r"\sum", "∑"), (r"\prod", "∏")])
def test_limits_sit_above_and_below(operator, symbol):
    for source in (operator, operator + r"\limits"):
        found, _ = tagged(source + "_1^2", big=symbol, low="1", high="2")
        assert found["high"][3] < found["big"][1] and found["low"][1] > found["big"][3]
        for name in ("low", "high"):
            assert centre_x(found[name]) == pytest.approx(centre_x(found["big"]), abs=0.05)


def test_integral_scripts_stay_at_the_side():
    found, _ = tagged(r"\int_1^2", big="∫", low="1", high="2")
    assert centre_x(found["low"]) > centre_x(found["big"])
    assert centre_x(found["high"]) > centre_x(found["big"])
    assert found["high"][3] < found["low"][1]
    assert found["high"][1] > found["big"][1] - 0.2 and found["low"][3] < found["big"][3] + 0.2


def test_limit_goes_under_lim():
    strokes = lay(r"\lim_{x}")
    below = [s for s in strokes if s.xy[:, 1].min() > 0.05]
    above = [s for s in strokes if s.xy[:, 1].min() <= 0.05]
    assert below
    assert centre_x(bounds(below)) == pytest.approx(centre_x(bounds(above)), abs=0.08)


def test_a_leading_or_following_minus_is_unary():
    def gap_after_minus(latex):
        found, _ = tagged(latex, minus="−", x="x")
        return found["x"][0] - found["minus"][2]

    binary = gap_after_minus("a - x")
    assert gap_after_minus("-x") < binary - 0.1
    assert gap_after_minus("a = -x") < binary - 0.1
    assert gap_after_minus("(-x)") < binary - 0.1


@pytest.mark.parametrize("kind", ["vec", "bar", "hat"])
def test_accents_sit_above(kind):
    found, others = tagged(rf"\{kind}{{x}}", body="x")
    assert others and bounds(others)[3] < found["body"][1]


def test_matrix_rows_and_columns():
    found, _ = tagged(r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}", a="1", b="2", c="3", d="4")
    assert found["a"][2] < found["b"][0] and found["c"][2] < found["d"][0]
    assert found["a"][3] < found["c"][1] and found["b"][3] < found["d"][1]
    assert centre_x(found["a"]) == pytest.approx(centre_x(found["c"]), abs=0.08)


def test_aligned_lines_up_the_relations_and_cases_align_left():
    found, others = tagged(r"\begin{aligned} abc &= 1 \\ d &< 2 \end{aligned}", eq="=", lt="<")
    assert found["eq"][0] == pytest.approx(found["lt"][0], abs=0.05)
    found, _ = tagged(r"\begin{cases} 1 \\ 234 \end{cases}", brace="{", one="1", two="2")
    assert found["one"][0] == pytest.approx(found["two"][0], abs=0.05)
    assert found["brace"][2] < found["one"][0]


def test_text_keeps_spaces_and_uses_the_writer():
    assert bounds(lay(r"a\text{ if }b"))[2] > bounds(lay(r"a\text{if}b"))[2] + 0.5
    asked = []

    def writer(text):
        asked.append(text)
        return [Stroke([(0, 0), (1, 1), (2, 0)])]

    _, top, _, bottom = bounds(lay(r"\text{so that } \sin", writer=writer))
    assert asked == ["so that", "sin"]
    assert top == pytest.approx(-0.70, abs=0.08) and bottom == pytest.approx(0, abs=0.08)


def test_library_then_writer_then_builtin():
    asked = []

    def writer(text):
        asked.append(text)
        return [Stroke([(0, 0), (5, 90)])]

    library = SymbolLibrary({"a": [[Stroke([(100, 200), (160, 300)])]]})
    own = symbol_strokes("a", rng(), library, writer)
    assert not asked and len(own) == 1 and height(bounds(own)) == pytest.approx(0.45, abs=0.08)
    assert len(symbol_strokes("7", rng(), library, writer)) == 1 and asked == ["7"]
    assert symbol_strokes("+", rng(), library, writer) and symbol_strokes("α", rng(), library, writer)
    assert asked == ["7"]


def test_a_flat_sample_is_fitted_by_width():
    library = SymbolLibrary({"−": [[Stroke([(0, 50), (900, 50)])]]})
    x0, y0, x1, y1 = bounds(symbol_strokes("−", rng(), library))
    assert x1 - x0 == pytest.approx(0.4, abs=0.05)
    assert (y0 + y1) / 2 == pytest.approx(-AXIS, abs=0.04)


def test_same_seed_same_output_and_other_seed_differs():
    source = r"\sum_{i=0}^n \frac{\sqrt{x_i}}{\left(1+\vec{v}\right)^2}"
    first, second, other = (layout_math(source, rng(seed)) for seed in (1, 1, 2))
    assert len(first) == len(second)
    assert all(np.array_equal(a.xy, b.xy) for a, b in zip(first, second))
    assert any(a.xy.shape != b.xy.shape or not np.allclose(a.xy, b.xy) for a, b in zip(first, other))


@pytest.mark.parametrize(
    "source",
    ["", "{}", r"\displaystyle", "x_{}", "^2", r"\sqrt{}", r"\frac{}{}", r"\vec{}", r"\left( \right)",
     r"\begin{matrix} \end{matrix}", r"\begin{pmatrix} 1 & \\ & 2 \end{pmatrix}", r"\text{}", r"x \! ~ y",
     r"\binom{n}{k}", r"{}^{14}C", r"90^\circ f'^2 \big( x \big|", r"\operatorname{argmax}_x"],
)
def test_odd_input(source):
    for stroke in lay(source):
        assert np.isfinite(stroke.xy).all()


def test_takes_a_parsed_tree_and_rejects_unknown_glyphs():
    assert layout_math(Row([Sym("x")]), rng())
    with pytest.raises(MathError):
        lay(r"\text{é}")
    with pytest.raises(MathError):
        lay(r"\unknown")


def test_limits_command_leaves_integral_limits_at_the_side():
    plain = layout_math(r"\int_0^1 x", np.random.default_rng(0))
    with_command = layout_math(r"\int\limits_0^1 x", np.random.default_rng(0))
    assert all(np.allclose(a.xy, b.xy) for a, b in zip(plain, with_command, strict=True))
