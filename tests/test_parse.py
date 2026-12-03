import pytest

from handwriting.maths.parse import (
    Accent, Delim, Frac, Matrix, MathError, Row, Scripts, Space, Sqrt, Sym, Text, parse,
)


def only(source):
    items = parse(source).items
    assert len(items) == 1
    return items[0]


def symbols(row):
    return [item.text for item in row.items]


def test_scripts_attach_to_the_previous_atom_in_either_order():
    for source in (r"x_i^2", r"x^2_i"):
        node = only(source)
        assert isinstance(node, Scripts)
        assert (node.base.text, node.sub.text, node.sup.text) == ("x", "i", "2")


def test_fractions_and_roots():
    frac = only(r"\frac{x+1}2")
    assert isinstance(frac, Frac) and symbols(frac.num) == ["x", "+", "1"] and frac.den.text == "2"
    root = only(r"\sqrt[3]{x}")
    assert isinstance(root, Sqrt) and symbols(root.index) == ["3"] and symbols(root.body) == ["x"]


def test_symbol_kinds():
    row = parse(r"\int \sin(\alpha) - 1 = 0")
    assert [(s.text, s.kind) for s in row.items[:5]] == [
        ("∫", "big"), ("sin", "func"), ("(", "open"), ("α", "ord"), (")", "close"),
    ]
    assert row.items[5].text == "−" and row.items[5].kind == "op"


def test_text_keeps_its_spaces():
    row = parse(r"x \text{ if x is odd} \quad \text{50\% of {them}}")
    assert row.items[1] == Text(" if x is odd")
    assert isinstance(row.items[2], Space)
    assert row.items[3] == Text("50% of them")


def test_stretched_brackets_and_environments():
    delim = only(r"\left. \frac{1}{2} \right|")
    assert isinstance(delim, Delim) and (delim.left, delim.right) == ("", "|")
    matrix = only(r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \\ \end{pmatrix}")
    assert isinstance(matrix, Matrix) and (matrix.left, matrix.right) == ("(", ")")
    assert [[cell.items[0].text for cell in row] for row in matrix.rows] == [["1", "0"], ["0", "1"]]
    cases = only(r"\begin{cases} x & x > 0 \end{cases}")
    assert cases.align_left and cases.left == "{"


def test_accents_style_commands_and_dollars():
    assert isinstance(only(r"$\vec{F}$"), Accent)
    assert only(r"\mathbf{v}") == Row([Sym("v")])


@pytest.mark.parametrize(
    "source",
    [r"\unknown", r"x^2^3", r"{x", r"x}", r"a & b", r"\frac{1}", r"\left( x", r"\right)",
     r"\begin{align} x \end{align}", r"\begin{matrix} x \end{pmatrix}", r"\text{a"],
)
def test_unsupported_or_broken_input_raises(source):
    with pytest.raises(MathError):
        parse(source)


def test_text_takes_plain_words_only():
    assert only(r"\text{a~b\,c {d} \{e\}}") == Text("a b c d {e}")
    for source in (r"\text{for $x>0$}", r"\text{\textbf{max}}"):
        with pytest.raises(MathError):
            parse(source)


def test_row_gaps_are_skipped_but_bracketed_cells_are_not():
    spaced = only(r"\begin{aligned} a \\[4pt] b \\* c \end{aligned}")
    assert [symbols(row[0]) for row in spaced.rows] == [["a"], ["b"], ["c"]]
    bracketed = only(r"\begin{matrix} a \\ [1] \end{matrix}")
    assert symbols(bracketed.rows[1][0]) == ["[", "1", "]"]


def test_very_deep_nesting_is_refused():
    with pytest.raises(MathError, match="deeply"):
        parse(r"\sqrt{" * 400 + "x" + "}" * 400)
