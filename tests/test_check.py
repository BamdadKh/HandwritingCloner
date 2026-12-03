import json

import pytest

from handwriting.solver import AnswerError, check_math, check_page, solve

CORRECT = {
    "linear": [r"2x + 3 = 7", r"2x = 4", r"x = 2"],
    "quadratic on two lines": [r"x^2 + x - 6 = 0", r"(x-2)(x+3) = 0", r"x = 2", r"x = -3"],
    "factor cases": [r"x^2 + x - 6 = 0", r"x - 2 = 0", r"x = 2", r"x + 3 = 0", r"x = -3"],
    "values joined by or": [r"x^2 - 5x + 6 = 0", r"x = 2 \text{ or } x = 3"],
    "values after a comma": [r"x^2 - 5x + 6 = 0", r"x = 2, 3"],
    "factors joined by or": [r"x^2 - 5x + 6 = 0", r"x - 2 = 0 \text{ or } x - 3 = 0", r"x = 2", r"x = 3"],
    "formula with pm": [
        r"2x^2 - 4x - 3 = 0",
        r"x = \frac{4 \pm \sqrt{16 + 24}}{4}",
        r"x \approx 2.58",
        r"x \approx -0.58",
    ],
    "surds": [r"x^2 - 2x - 1 = 0", r"x = 1 \pm \sqrt{2}"],
    "plus or minus": [r"x^2 = 49", r"x = \pm \sqrt{49} = \pm 7"],
    "simultaneous": [r"x + y = 5", r"x - y = 1", r"2x = 6", r"x = 3", r"y = 2"],
    "substitution for a quartic": [
        r"x^4 - 5x^2 + 4 = 0", r"u = x^2", r"u^2 - 5u + 4 = 0", r"u = 1", r"u = 4",
        r"x = \pm 1", r"x = \pm 2",
    ],
    "extraneous root": [r"\sqrt{x + 2} = x", r"x^2 - x - 2 = 0", r"x = 2", r"x = -1"],
    "expansion": [r"(x+1)^2 - 4 = x^2 + 2x - 3 = (x+3)(x-1)"],
    "continuation": [r"(2x+1)^2 - 1", r"= 4x^2 + 4x", r"= 4x(x+1)"],
    "numbers": [r"\frac{3}{4} + \frac{1}{6} = \frac{9 + 2}{12} = \frac{11}{12}", r"2^{10} = 1024"],
    "rounding": [r"\frac{2}{3} \approx 0.667", r"\sqrt{2} = 1.41", r"\pi \cdot 3^2 \approx 28.3"],
    "logs": [r"\log_2 8 = 3", r"\log 1000 = 3", r"\ln e^2 = 2", r"\ln x^2 = 2 \ln x"],
    "domain": [r"\sqrt{x^2} = x", r"\frac{x^2 - 1}{x - 1} = x + 1", r"\sqrt{x - 10}\sqrt{x - 10} = x - 10"],
    "trigonometry": [
        r"\sin^2 x + \cos^2 x = 1", r"\sin 2\theta = 2 \sin \theta \cos \theta",
        r"\sin^{-1} \frac{1}{2} = \frac{\pi}{6}", r"\sin 30^\circ = 0.5", r"\tan x = \frac{\sin x}{\cos x}",
    ],
    "angle answers": [r"\sin \theta = 0.5", r"\theta = 30^\circ"],
    "absolute value": [r"|x - 1| = 3", r"x - 1 = 3", r"x = 4", r"x - 1 = -3", r"x = -2"],
    "derivative": [r"y = x^3 - 3x", r"\frac{dy}{dx} = 3x^2 - 3", r"3x^2 - 3 = 0", r"x = \pm 1"],
    "product rule": [r"\frac{d}{dx}\left(x^2 \sin x\right) = 2x \sin x + x^2 \cos x = x(2 \sin x + x \cos x)"],
    "chain rule": [r"u = x^2 + 1", r"y = u^3", r"\frac{du}{dx} = 2x", r"\frac{d}{dx}(x^2+1)^3 = 6x(x^2+1)^2"],
    "primes": [r"f(x) = x^3 - 3x", r"f'(x) = 3x^2 - 3", r"f''(x) = 6x", r"f'(x) = 0", r"x = 1", r"x = -1",
               r"f(1) = 1 - 3 = -2", r"f''(1) = 6"],
    "stationary point": [r"h = 20t - 5t^2", r"\frac{dh}{dt} = 20 - 10t = 0", r"t = 2", r"h = 40 - 20 = 20"],
    "by parts": [
        r"u = x", r"dv = e^x dx", r"du = dx", r"v = e^x",
        r"\int x e^x \, dx = uv - \int v \, du",
        r"= x e^x - \int e^x \, dx",
        r"= x e^x - e^x + C",
    ],
    "by parts primes": [r"u = x", r"u' = 1", r"v' = \cos x", r"v = \sin x",
                        r"\int x \cos x \, dx = x \sin x - \int \sin x \, dx = x \sin x + \cos x + C"],
    "substitution": [
        r"u = x^2", r"du = 2x \, dx", r"\frac{1}{2} du = x \, dx",
        r"\int 2x e^{x^2} \, dx = \int e^u \, du = e^u + C = e^{x^2} + C",
    ],
    "constant absorbed": [r"\int (x + 1) \, dx = \frac{(x+1)^2}{2} + C = \frac{x^2}{2} + x + C"],
    "cyclic parts": [
        r"I = \int e^x \sin x \, dx",
        r"I = e^x \sin x - \int e^x \cos x \, dx",
        r"I = e^x \sin x - e^x \cos x - I",
        r"2I = e^x (\sin x - \cos x)",
        r"I = \frac{e^x}{2} (\sin x - \cos x) + C",
    ],
    "reciprocal": [r"\int \frac{dx}{x} = \ln |x| + C", r"\int \frac{2x \, dx}{x^2+1} = \ln(x^2 + 1) + C"],
    "definite": [
        r"\int_0^1 x^2 \, dx = \left[ \frac{x^3}{3} \right]_0^1 = \frac{1}{3}",
        r"\int_0^{\pi} \sin x \, dx = [-\cos x]_0^{\pi} = 2",
        r"\int_0^{\infty} e^{-x} \, dx = 1",
        r"\int_0^a 2t \, dt = a^2",
    ],
    "unknown limit": [r"\int_0^a x \, dx = 8", r"\frac{a^2}{2} = 8", r"a = 4"],
    "sums": [r"\sum_{k=1}^{n} k = \frac{n(n+1)}{2}", r"\sum_{k=1}^{4} k^2 = 30", r"\prod_{k=1}^{4} k = 4!"],
    "limits": [
        r"\lim_{x \to 0} \frac{\sin x}{x} = 1",
        r"\lim_{x \to 2} \frac{x^2 - 4}{x - 2} = \lim_{x \to 2} (x + 2) = 4",
        r"\lim_{x \to \infty} \frac{2x + 1}{x} = 2",
    ],
    "kinematics": [r"v^2 = u^2 + 2as", r"u = 0", r"a = 9.8", r"s = 10", r"v^2 = 0 + 2 \times 9.8 \times 10 = 196",
                   r"v = 14"],
    "rounded physics": [r"s = \frac{1}{2} g t^2", r"g = 9.8", r"s = 10", r"t^2 = \frac{20}{9.8}",
                        r"t \approx 1.43"],
    "givens then formula": [r"u = 2", r"a = 3", r"t = 4", r"v = u + at = 2 + 3 \times 4 = 14",
                            r"s = ut + \frac{1}{2}at^2 = 8 + 24 = 32"],
    "scientific notation": [r"E = \frac{h c}{L}", r"h = 6.63 \times 10^{-34}", r"c = 3 \times 10^{8}",
                            r"L = 5 \times 10^{-7}", r"E \approx 3.98 \times 10^{-19}"],
    "rearranging": [r"a x + b = c", r"x = \frac{c - b}{a}"],
    "matrices": [
        r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} 1 \\ 1 \end{pmatrix} = "
        r"\begin{pmatrix} 3 \\ 7 \end{pmatrix}",
        r"\begin{vmatrix} 1 & 2 \\ 3 & 4 \end{vmatrix} = -2",
    ],
    "reused letter in parts": [r"2x = 4", r"x = 2", r"3x = 9", r"x = 3"],
    "projectile": [
        r"u = 20", r"g = 10", r"v = u - gt", r"v = 0", r"20 - 10t = 0", r"t = 2",
        r"h = ut - \frac{1}{2} g t^2 = 40 - 20 = 20", r"h = 0", r"20t - 5t^2 = 0", r"t = 0", r"t = 4",
    ],
    "tangent": [r"y = x^2", r"\frac{dy}{dx} = 2x", r"x = 3", r"\frac{dy}{dx} = 6", r"y = 9",
                r"y - 9 = 6(x - 3)", r"y = 6x - 9", r"\frac{dy}{dx} = 2x"],
    "gradient before the tangent": [r"\frac{dy}{dx} = 2x", r"y = 6x - 9"],
    "by parts twice": [
        r"u = x^2", r"dv = e^x dx", r"du = 2x \, dx", r"v = e^x",
        r"\int x^2 e^x \, dx = x^2 e^x - \int 2x e^x \, dx",
        r"u = 2x", r"dv = e^x dx", r"du = 2 \, dx", r"v = e^x",
        r"\int 2x e^x \, dx = 2x e^x - 2 e^x + C",
        r"\int x^2 e^x \, dx = x^2 e^x - 2x e^x + 2e^x + C",
    ],
    "trig substitution": [
        r"x = \sin \theta", r"dx = \cos \theta \, d\theta",
        r"\int \frac{1}{\sqrt{1 - x^2}} \, dx = \int 1 \, d\theta = \theta + C = \arcsin x + C",
    ],
    "partial fractions": [
        r"\frac{1}{x(x+1)} = \frac{A}{x} + \frac{B}{x+1}", r"1 = A(x+1) + Bx",
        r"x = 0", r"A = 1", r"x = -1", r"B = -1",
    ],
    "differential equation": [r"\frac{dy}{dx} = 2x", r"y = x^2 + C", r"y = 3", r"x = 1", r"3 = 1 + C", r"C = 2"],
    "simultaneous by substitution": [
        r"2x + y = 7", r"x - y = 2", r"x = y + 2", r"2(y + 2) + y = 7", r"3y = 3", r"y = 1", r"x = 3",
    ],
    "two phases": [r"u = 0", r"a = 2", r"t = 5", r"v = u + at = 10",
                   r"u = 10", r"a = -1", r"t = 4", r"v = u + at = 6"],
    "huge numbers": [r"x = 10^{1000}", r"y = x^{1000}", r"z = y^{1000} = 1", r"e^{e^{e^{10}}} = 1",
                     r"\sum_{k=1}^{100000000} k = 1", r"\int_0^1 \sin\left(\frac{1}{x}\right) \, dx = 0.5"],
    "cases then restated answers": [
        r"x^2 - 5x + 6 = 0", r"(x - 2)(x - 3) = 0",
        r"x - 2 = 0 \Rightarrow x = 2", r"x - 3 = 0 \Rightarrow x = 3", r"x = 2", r"x = 3",
    ],
    "cases without a product then restated": [
        r"|x - 1| = 3", r"x - 1 = 3", r"x = 4", r"x - 1 = -3", r"x = -2", r"x = 4", r"x = -2",
    ],
    "sum split in two": [
        r"\sum_{k=1}^{50}(2k-1)=2\sum_{k=1}^{50}k-\sum_{k=1}^{50}1",
        r"=2\cdot\frac{50 \cdot 51}{2}-50", r"=2550-50", r"=2500",
    ],
    "numbers then rounded": [
        r"t = \sqrt{\frac{2h}{g}}", r"t = \sqrt{\frac{2 \cdot 20}{9.81}}", r"t \approx 2.02",
    ],
    "two roots then one rounded": [r"x = 1 + \sqrt{2}", r"x = 1 - \sqrt{2}", r"x \approx 2.414"],
}


@pytest.mark.parametrize("name", CORRECT)
def test_correct_work_is_never_rejected(name):
    report = check_math(CORRECT[name])
    assert not report.failed, [(s.latex, s.reason) for s in report.failed]


@pytest.mark.parametrize(
    "name, line",
    [
        ("linear", 2), ("formula with pm", 2), ("surds", 1), ("numbers", 0), ("derivative", 1),
        ("by parts", 6), ("definite", 0), ("limits", 0), ("kinematics", 5), ("primes", 1),
        ("sums", 1), ("matrices", 0), ("substitution", 3), ("cases then restated answers", 4),
        ("cases then restated answers", 5), ("sum split in two", 0), ("numbers then rounded", 2),
    ],
)
def test_correct_work_is_verified(name, line):
    step = check_math(CORRECT[name]).steps[line]
    assert step.status == "passed", step


# The lines of a solution and the index of the one that is wrong.
WRONG = {
    "linear": ([r"2x + 3 = 7", r"2x = 10", r"x = 5"], 2),
    "one of two roots": ([r"x^2 + x - 6 = 0", r"x = 2", r"x = 3"], 2),
    "wrong factors": ([r"x^2 - 5x + 6 = 0", r"(x-2)(x-4) = 0", r"x = 2", r"x = 4"], 3),
    "wrong formula": ([r"x^2 - 3x - 4 = 0", r"x = \frac{-3 \pm \sqrt{9 + 16}}{2}"], 1),
    "arithmetic": ([r"3 \times 4 + 5 = 18"], 0),
    "arithmetic in a chain": ([r"\frac{1}{2} + \frac{1}{3} = \frac{2}{5}"], 0),
    "bad decimal": ([r"\frac{2}{3} \approx 0.75"], 0),
    "expansion in a chain": ([r"y = (x+1)^2 = x^2 + 1"], 0),
    "simultaneous": ([r"x + y = 5", r"x - y = 1", r"x = 4", r"y = 1"], None),
    "derivative": ([r"\frac{d}{dx} x^3 = 2x^2"], 0),
    "derivative of a given y": ([r"y = x^2 \sin x", r"\frac{dy}{dx} = 2x \cos x"], 1),
    "simplifying a derivative": ([r"\frac{d}{dx} (x+1)^2 = 2(x+1) = 2x + 1"], 0),
    "prime": ([r"f(x) = x^3 - 3x", r"f'(x) = 3x^2 + 3"], 1),
    "integral sign": ([r"\int x e^x \, dx = x e^x + e^x + C"], 0),
    "by parts v": ([r"u = x", r"dv = \cos x \, dx", r"v = -\sin x"], 2),
    "differential": ([r"u = x^2 + 1", r"du = x \, dx"], 1),
    "later by parts step": ([r"\int x e^x \, dx = x e^x - \int e^x \, dx", r"= x e^x - x + C"], 1),
    "substitution": ([r"u = x^2", r"\int 2x e^{x^2} \, dx = \int e^u \, du = u e^u + C"], 1),
    "definite": ([r"\int_0^1 x^2 \, dx = \frac{1}{2}"], 0),
    "evaluating limits": ([r"\int_1^2 2x \, dx = \left[ x^2 \right]_1^2 = 5"], 0),
    "sum": ([r"\sum_{k=1}^{n} k = \frac{n(n-1)}{2}"], 0),
    "limit": ([r"\lim_{x \to 0} \frac{\sin 2x}{x} = 1"], 0),
    "trig": ([r"\int \sin^2 x \, dx = \frac{\sin^3 x}{3} + C"], 0),
    "kinematics": ([r"v^2 = u^2 + 2as", r"u = 0", r"a = 2", r"s = 9", r"v = 18"], 4),
    "substituted formula": ([r"u = 2", r"a = 3", r"t = 4", r"v = u + at = 2 + 3 \times 4 = 20"], 3),
    "wrong given substitution": ([r"u = 2", r"a = 3", r"t = 4", r"v = u + at = 20"], 3),
    "rounded answer": ([r"t^2 = \frac{20}{9.8}", r"t \approx 1.8"], 1),
    "matrix": ([r"\begin{vmatrix} 1 & 2 \\ 3 & 4 \end{vmatrix} = 2"], 0),
    "final answer after cases": (
        [r"x^2 - 5x + 6 = 0", r"(x - 2)(x - 3) = 0", r"x - 2 = 0 \Rightarrow x = 2",
         r"x - 3 = 0 \Rightarrow x = 3", r"x = 2", r"x = 4"], 5),
    "case solved wrongly": (
        [r"x^2 - 5x + 6 = 0", r"(x - 2)(x - 3) = 0", r"x - 2 = 0 \Rightarrow x = 2",
         r"x - 3 = 0 \Rightarrow x = -3"], 3),
    "cases of wrong factors": (
        [r"x^2 - 5x + 6 = 0", r"(x - 2)(x - 4) = 0", r"x - 2 = 0 \Rightarrow x = 2",
         r"x - 4 = 0 \Rightarrow x = 4"], 3),
    "split sum": ([r"\sum_{k=1}^{50}(2k-1) = 2\sum_{k=1}^{50}k - \sum_{k=1}^{50}2"], 0),
    "rounding the line above": (
        [r"t = \sqrt{\frac{2h}{g}}", r"t = \sqrt{\frac{2 \cdot 20}{9.81}}", r"t \approx 2.5"], 2),
}


@pytest.mark.parametrize("name", WRONG)
def test_wrong_steps_are_caught(name):
    lines, bad = WRONG[name]
    report = check_math(lines)
    assert report.failed, [(s.latex, s.status, s.reason) for s in report.steps]
    if bad is not None:
        assert [s.latex for s in report.failed] == [lines[bad]]


def test_a_failed_answer_names_the_equation():
    step = check_math([r"2x + 3 = 7", r"x = 5"]).failed[0]
    assert "x = 5" in step.reason and "2x + 3 = 7" in step.reason


@pytest.mark.parametrize(
    "line",
    [
        r"\therefore x = 2",
        r"x > 3",
        r"v = 6 \text{ m/s}",
        r"a = 9.8 \, \mathrm{m/s^2}",
        r"s = 20 \, m",
        r"\vec{F} = m \vec{a}",
        r"z = 3 + 2i",
        r"x \in \{1, 2\}",
        r"2\frac{1}{2} = \frac{5}{2}",
        r"\binom{4}{2} = 6",
        r"x^2 \text{ if } x > 0",
        r"\int u \, dv = uv - \int v \, du",
        r"\frac{d}{dx} y^2 = 2y \frac{dy}{dx}",
        r"\sin 30 = 0.5",
        r"9^{9^{9}} = 1",
        r"\sum_{k=1}^{\infty} \frac{1}{k} = 2",
        r"\int_{-1}^{1} \frac{1}{x^2} \, dx = -2",
        r"10000! = 1",
        r"\max(1, 2) = 2",
        r"x = \frac{",
    ],
)
def test_what_cannot_be_handled_is_unchecked(line):
    step = check_math([line]).steps[0]
    assert step.status == "unchecked" and step.reason, step


def test_text_that_rejects_a_root_is_respected():
    page = {"items": [
        {"type": "math", "at": [0.1, 0.1], "latex": r"x^2 - x - 2 = 0"},
        {"type": "math", "at": [0.1, 0.2], "latex": "x = 2"},
        {"type": "math", "at": [0.1, 0.3], "latex": "x = -2"},
        {"type": "text", "at": [0.1, 0.4], "text": "reject x = -2"},
    ]}
    assert not check_page(page).failed


def test_part_labels_start_afresh():
    page = {"items": [
        {"type": "text", "at": [0.1, 0.05], "text": "(a)"},
        {"type": "math", "at": [0.1, 0.1], "latex": "y = 2x"},
        {"type": "math", "at": [0.1, 0.2], "latex": "x = 1"},
        {"type": "math", "at": [0.1, 0.25], "latex": "y = 2"},
        {"type": "text", "at": [0.1, 0.3], "text": "(b)"},
        {"type": "math", "at": [0.1, 0.4], "latex": "x = 5"},
        {"type": "math", "at": [0.1, 0.5], "latex": "y = 7"},
    ]}
    assert not check_page(page).failed


def _page(*lines):
    return {"items": [
        {"id": f"m{n}", "type": "math", "at": [0.1, 0.1 + 0.05 * n], "latex": s} for n, s in enumerate(lines)
    ]}


def _runner(*pages):
    replies, prompts = iter(pages), []

    def run(prompt):
        prompts.append(prompt)
        return json.dumps(next(replies))

    return run, prompts


def test_solve_sends_back_the_wrong_step():
    good = _page("2x + 3 = 7", "x = 2")
    run, prompts = _runner(_page("2x + 3 = 7", "x = 5"), good)
    assert solve("2x + 3 = 7", [], run=run) == good
    assert len(prompts) == 2
    assert "x = 5   (" in prompts[1] and "found these steps wrong" in prompts[1]


def test_solve_raises_when_the_step_stays_wrong():
    bad = _page(r"\int x \, dx = x^2 + C")
    run, prompts = _runner(bad, bad)
    with pytest.raises(AnswerError, match="x\\^2") as caught:
        solve("integrate x", [], run=run)
    assert caught.value.page == bad and caught.value.report.failed and len(prompts) == 2


def test_solve_accepts_what_it_cannot_check():
    page = _page("x > 0")
    run, prompts = _runner(page)
    assert solve("p", [], run=run) == page and len(prompts) == 1
