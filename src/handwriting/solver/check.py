r"""Independent checking of the math on a solved page.

Math items are read top to bottom. For each ``a = b``:

- numbers, and expressions that agree at random points, are verified; a step
  with an integral, derivative, limit or sum must agree;
- ``x = ...`` records a value for x. If x was in an earlier equation, the value
  is substituted back into it;
- anything else is an equation, which later answers have to satisfy.

Each item ends up ``passed``, ``failed`` or ``unchecked``. Rejecting a correct
solution is costly, so whenever a step has a reasonable second reading it is left
unchecked.
"""

import itertools
import random
import re
from dataclasses import dataclass

import mpmath as mp
import sympy as sp

from ..maths.parse import Frac, MathError, Row, Space, Sym, Text, parse
from .convert import (
    APPLY, BETWEEN, DERIV, FACTORIAL, LIMIT, LOG, PRIMED, PRODUCT, TOTAL,
    Converter, Unchecked, differential_at, is_letter, plain, text_of, walk,
)
from .numeric import Evaluator, Undefined, free, is_antiderivative, nodes

PASSED, FAILED, UNCHECKED = "passed", "failed", "unchecked"

SEPARATING_WORDS = {"", "or", "and", "so", "hence", "therefore", "thus", "then", "let", "put", "where"}
CONDITION_WORDS = {"if", "when", "at", "for"}
TRIG = (sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot)
# Letters that usually stand for a function of something, so are not constants in calculus.
DEPENDENT = {"u", "v", "y", "f", "g", "h"}
# Substitution letters, redefined freely, as in integrating by parts twice.
REUSED = {"u", "v", "w"}
REJECTION = re.compile(r"reject|extraneous|discard|invalid|not valid|not a |no solution|does not", re.I)
PART = re.compile(r"^\s*(\(([a-h]|i{1,3}|iv|v)\)|[a-h]\)|part\b|question\b)", re.I)
UNIT_FONT = re.compile(r"\\(?:mathrm|mathsf|rm)\s*\{(?!\s*[dei]\s*\})")


@dataclass
class Step:
    id: str | None
    latex: str
    status: str
    reason: str = ""


@dataclass
class Report:
    steps: list[Step]

    @property
    def failed(self) -> list[Step]:
        return [s for s in self.steps if s.status == FAILED]

    @property
    def passed(self) -> list[Step]:
        return [s for s in self.steps if s.status == PASSED]

    @property
    def unchecked(self) -> list[Step]:
        return [s for s in self.steps if s.status == UNCHECKED]


@dataclass
class Side:
    """One side of a relation: its expression for each choice of ``\\pm``."""

    variants: list | None
    error: str = ""
    decimal: bool = False
    unit: float | None = None  # last decimal place, when the side is a single number
    literal: bool = False  # written as a number, not as something to work out


@dataclass
class Value:
    expr: object
    line: int
    approx: float | None  # size of the last place if rounded, 0 if rounded but unknown, None if exact
    literal: bool = False


@dataclass
class Equation:
    pairs: list  # holds if any (left, right) pair does
    line: int
    rounded: bool
    definition: bool = False


def check_page(page: dict) -> Report:
    """Check every math item of a page description."""
    items = [i for i in page.get("items", []) if i.get("type") in ("math", "text")]
    items.sort(key=lambda i: (i["at"][1], i["at"][0]))
    checker = _Checker(rejects=any(REJECTION.search(i.get("text", "")) for i in items if i["type"] == "text"))
    with mp.workdps(30):
        for item in items:
            if item["type"] == "text":
                if PART.match(item["text"]):
                    checker.new_part()
            else:
                checker.line(item.get("id"), item["latex"])
        return checker.report()


def check_math(lines: list[str]) -> Report:
    """Check LaTeX strings as consecutive lines of one solution."""
    return check_page({"items": [{"type": "math", "at": [0.1, 0.01 * n], "latex": s} for n, s in enumerate(lines)]})


# Reading a line.


def _split(items: list) -> list[tuple[str, list]]:
    """``(separator word, items)`` for each statement on a line."""
    segments, current, word, depth = [], [], "", 0
    for item in items:
        symbol = text_of(item)
        if isinstance(item, Sym) and item.kind == "open":
            depth += 1
        elif symbol is not None and symbol in (")", "]", "}", "⟩"):
            depth -= 1
        separator = None
        if depth == 0:
            if isinstance(item, Sym) and item.text in (",", ";", "⇒", "⇔", "."):
                if item.text != "." or item is items[-1]:
                    separator = ""
            elif isinstance(item, Space) and item.width >= 1:
                separator = ""
            elif isinstance(item, Text):
                said = item.text.strip(" ,.:;").lower()
                if said in CONDITION_WORDS:
                    raise Unchecked("a conditional statement")
                if said in SEPARATING_WORDS:
                    separator = said
        if separator is None:
            current.append(item)
        else:
            if current:
                segments.append((word, current))
                current, word = [], separator
            else:
                word = separator or word
    if current:
        segments.append((word, current))
    return segments


def _relations(items: list) -> tuple[list[list], list[str]]:
    sides, relations = [[]], []
    for item in items:
        if isinstance(item, Sym) and item.kind == "rel" and item.text not in ("→", ":"):
            relations.append(item.text)
            sides.append([])
        else:
            sides[-1].append(item)
    sides = [[] if all(isinstance(n, Space) for n in side) else side for side in sides]
    return sides, relations


def _decimals(items: list) -> tuple[bool, float | None, bool]:
    """Whether the side holds a decimal, its last place if only a number, and whether it is one."""
    found = any(isinstance(n, Sym) and n.text == "." for item in items for n in walk(item))
    symbols = [plain(n) for n in items if not isinstance(n, Space)]
    if symbols and symbols[0] in ("−", "±", "+"):
        symbols = symbols[1:]
    literal = bool(symbols) and all(s and (s.isdigit() or s == ".") for s in symbols)
    if found and literal and symbols.count(".") == 1:
        return found, 10.0 ** -(len(symbols) - 1 - symbols.index(".")), literal
    return found, None, literal


def _has_differential(items: list) -> bool:
    """A ``d x`` on its own or on top of a fraction, but not as d/dx."""
    if any(differential_at(items, i) for i in range(len(items))):
        return True
    for item in items:
        if isinstance(item, Frac) and isinstance(item.num, Row):
            below = isinstance(item.den, Row) and differential_at(item.den.items, 0)
            if not below and any(differential_at(item.num.items, i) for i in range(len(item.num.items))):
                return True
    return False


def _function_heads(sides: list[list]) -> set[str]:
    """Names defined here as ``x(t) = ...``, which are not products."""
    head = sides[0]
    if len(sides) < 2 or len(head) != 4 or plain(head[1]) != "(" or plain(head[3]) != ")":
        return set()
    name, argument = plain(head[0]), plain(head[2])
    if not (is_letter(name) and is_letter(argument)):
        return set()
    used = {text_of(n) for item in sides[1] for n in walk(item)}
    return {name} if argument in used and name not in used else set()


# Comparing values.


def _close(a, b, rounded: bool = False, unit: float | None = None, loose: bool = False, approx: bool = False) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            raise Unchecked("different shapes")
        return all(_close(x, y, rounded, unit, loose, approx) for x, y in zip(a, b))
    if mp.isinf(a) or mp.isinf(b):
        return a == b
    size = max(abs(a), abs(b))
    allowed = size * mp.mpf("1e-7") + mp.mpf("1e-25")
    if loose:  # quadrature and limits
        allowed = size * mp.mpf("1e-5") + mp.mpf("1e-7")
    if rounded:
        allowed = max(allowed, size * mp.mpf("0.02" if approx else "0.005"), mp.mpf(unit or 0))
    return abs(a - b) <= allowed


def _any_node(expr, *kinds) -> bool:
    return any(isinstance(n, sp.Integral) and sp.Integral in kinds or getattr(n, "func", None) in kinds
               for n in nodes(expr))


def _loose(a, b) -> bool:
    """Whether quadrature or a limit limits the precision."""
    return _any_node(a, sp.Integral, LIMIT) or _any_node(b, sp.Integral, LIMIT)


def _is_operator(expr) -> bool:
    """An integral, derivative, limit or sum: a step that must hold as written."""
    if _any_node(expr, sp.Integral, DERIV, LIMIT, TOTAL, PRODUCT, BETWEEN, PRIMED):
        return True
    return any(getattr(n, "func", None) == APPLY and n.args[2] != 0 for n in nodes(expr))


def _integer_names(*exprs) -> set[str]:
    """Names that only make sense as whole numbers."""
    names = set()
    for expr in exprs:
        for node in nodes(expr):
            if getattr(node, "func", None) in (TOTAL, PRODUCT):
                names |= free(node.args[2]) | free(node.args[3])
            elif getattr(node, "func", None) == FACTORIAL:
                names |= free(node.args[0])
    return names


def _points(names: list[str], integers: set[str], positive: bool):
    generator = random.Random(1 if positive else 2)
    ranges = [(0.05, 0.95), (1.05, 3.0), (3.0, 12.0)]
    for trial in range(6 if positive else 12):
        point = {}
        for name in names:
            if name in integers:
                point[name] = mp.mpf(generator.randint(1, 9))
                continue
            low, high = ranges[trial % 3] if len(names) == 1 else generator.choice(ranges)
            sign = 1 if positive or (len(names) > 1 and generator.random() < 0.5) else -1
            point[name] = mp.mpf(sign * generator.uniform(low, high))
        yield point
        if not names:
            return


def _compare(a, b, definitions, functions, base=None, rounded=False, unit=None, approx=False,
             log_base=None, degrees=False) -> str:
    """``yes`` if they agree wherever tried, ``no`` if nowhere, otherwise ``mixed``.

    With ``base`` the derivatives by that name are compared.
    """
    evaluator = Evaluator(definitions, functions, seconds=4.0, log_base=log_base, degrees=degrees)
    names = evaluator.depends(a) | evaluator.depends(b)
    names = {n for n in names if n not in definitions}
    if base:
        names.add(base)
    loose = _loose(a, b)
    integers = _integer_names(a, b)
    agreed = tried = 0
    for positive in (True, False):
        for point in _points(sorted(names), integers, positive):
            try:
                if base:
                    left, right = (evaluator.derivative(e, base, point) for e in (a, b))
                else:
                    left, right = (evaluator.value(e, point) for e in (a, b))
                agreed += _close(left, right, rounded, unit, loose, approx)
                tried += 1
            except Undefined:
                continue
        if positive and tried >= (2 if names else 1) and agreed == tried:
            return "yes"
        if not names:
            break
    if not tried or (agreed == 0 and names and tried < 3):
        raise Unchecked("could not be evaluated")
    return "yes" if agreed == tried else "no" if agreed == 0 else "mixed"


class _Checker:
    def __init__(self, rejects: bool = False):
        self.rejects = rejects  # the page says that some root is rejected
        self.ids: list = []
        self.latex: list[str] = []
        self.marks: list[list[tuple[str, str]]] = []
        self.new_part()

    def new_part(self):
        if self.marks:
            self.finish()
        self.values: dict[str, list[Value]] = {}
        self.answered: set[str] = set()
        self.verified: dict = {}  # name -> values that have satisfied an equation
        self.stated: dict = {}  # name -> every value written, including replaced ones
        self.definitions: dict = {}  # name -> expression in other names
        self.functions: dict = {}  # name -> (variable, expression)
        self.equations: list[Equation] = []
        self.rates: dict = {}  # name -> (variable, derivative, from dy/dx), to check a later value
        self.ambiguous: set[str] = set()
        self.dependent: set[str] = set()
        self.matrices: set[str] = set()
        self.suspects: list = []
        self.previous = None  # (target name, last side, antiderivative base) of the line above

    def mark(self, number: int, status: str, reason: str = ""):
        self.marks[number].append((status, reason))

    def report(self) -> Report:
        self.finish()
        steps = []
        for ident, latex, marks in zip(self.ids, self.latex, self.marks):
            by_status = {s: [r for t, r in marks if t == s and r] for s in (FAILED, UNCHECKED, PASSED)}
            statuses = {s for s, _ in marks}
            status = FAILED if FAILED in statuses else UNCHECKED if UNCHECKED in statuses or not marks else PASSED
            # A line that was only waiting to be verified later, and then was, has passed.
            if status == UNCHECKED and PASSED in statuses and all(r == "pending" for r in by_status[UNCHECKED]):
                status = PASSED
            reasons = [r for r in by_status[status] if r != "pending"]
            if status == UNCHECKED and not reasons:
                reasons = ["nothing to verify it against"]
            steps.append(Step(ident, latex, status, "; ".join(dict.fromkeys(reasons))))
        return Report(steps)

    def line(self, ident, latex: str):
        number = len(self.latex)
        self.ids.append(ident)
        self.latex.append(latex)
        self.marks.append([])
        previous, self.previous = self.previous, None
        try:
            if len(latex) > 600:
                raise Unchecked("too long to check")
            if UNIT_FONT.search(latex):
                raise Unchecked("units or upright names")
            segments = _split(parse(latex).items)
            last_target = None
            for word, items in segments:
                try:
                    last_target = self.segment(number, items, previous, last_target)
                except Unchecked as error:
                    self.mark(number, UNCHECKED, str(error))
                    last_target = None
                previous = None
            if any(word == "or" for word, _ in segments):
                self._either(number)
        except MathError as error:
            self.mark(number, UNCHECKED, f"not understood: {error}")
        except Unchecked as error:
            self.mark(number, UNCHECKED, str(error))
        except Exception as error:  # a checker bug must never reject or stop a solution
            self.mark(number, UNCHECKED, f"could not be checked ({type(error).__name__})")

    def _either(self, number: int):
        """Equations joined by "or" on one line hold if any one does."""
        new = [e for e in self.equations if e.line == number and not e.definition]
        if len(new) > 1:
            pairs = [p for e in new for p in e.pairs]
            self.equations = [e for e in self.equations if e not in new]
            self.equations.append(Equation(pairs, number, any(e.rounded for e in new)))

    def convert(self, items: list, differentials: bool, functions: set, variable) -> Side:
        decimal, unit, literal = _decimals(items)
        signs = [1, -1] if any(plain(n) in ("±", "∓") for item in items for n in walk(item)) else [1]
        try:
            variants = [Converter(s, differentials, functions, variable).convert(items) for s in signs]
            if any(free(v) & self.matrices for v in variants):
                raise Unchecked("arithmetic with a named matrix")
        except Unchecked as error:
            return Side(None, str(error))
        except Exception as error:
            return Side(None, f"could not be read ({type(error).__name__})")
        return Side(variants, "", decimal, unit, literal)

    # One statement: sides joined by relations.

    def segment(self, number: int, items: list, previous, last_target):
        sides, relations = _relations(items)
        if any(r not in ("=", "≈", "≡") for r in relations):
            raise Unchecked("not an equality")
        functions = set(self.functions) | _function_heads(sides)
        differential = (
            bool(relations)
            and not any(text_of(n) == "∫" for item in items for n in walk(item))
            and all(_has_differential(s) for s in sides if s)
        )
        integrals = {differential_at(items, i) for i in range(len(items))} - {None}
        variable = next(iter(integrals)) if len(integrals) == 1 else None

        continued = bool(relations) and not sides[0]
        if continued:
            sides = sides[1:]
        if any(not s for s in sides):
            raise Unchecked("a side is missing")
        converted = [self.convert(s, differential, functions, variable) for s in sides]

        if continued:
            if not previous or previous[1] is None:
                raise Unchecked("continues a line that could not be read")
            target, before, base = previous
            approx = [relations[0] == "≈", *[r == "≈" for r in relations[1:]]]
            base = self.chain(number, [before, *converted], approx, base, strict=True)
            final = converted[-1]
            if target and final.variants and not any(free(v) for v in final.variants):
                self.values[target] = [v for v in self.values.get(target, []) if v.line != number - 1]
                self._record(target, final, number, approx[-1])
            self.previous = (target, final if final.variants else None, base)
            return target

        approx = [r == "≈" for r in relations]
        if not relations:
            return self.bare(number, converted[0], last_target, sides[0])
        if differential:
            self.differential(number, converted)
            return None
        return self.statement(number, converted, approx, functions)

    def bare(self, number: int, side: Side, last_target, items):
        """No relation: a further value as in ``x = 2, -3``, or the start of a chain."""
        if side.variants is None:
            raise Unchecked(side.error)
        digits = [plain(n) for n in items]
        if last_target and not any(free(v) for v in side.variants):
            if len(digits) == 3 and all(d and d.isdigit() for d in digits):
                raise Unchecked("could be a thousands separator")
            self._record(last_target, side, number, False)
            self.mark(number, UNCHECKED, "pending")
            return last_target
        self.previous = (None, side, None)
        raise Unchecked("an expression with nothing to compare it to")

    def statement(self, number: int, sides: list[Side], approx: list[bool], functions: set):
        first = sides[0]
        head = first.variants[0] if first.variants and len(first.variants) == 1 else None
        rest = sides[1:]
        target, base = None, None

        if isinstance(head, sp.Symbol) and head.name not in ("C", "c_1"):
            name = head.name
            integral = name in self.definitions and Evaluator(self.definitions).has_antiderivative(head)
            recursive = any(name in free(v) for s in rest if s.variants for v in s.variants)
            if not integral and not recursive:
                target = name
                self.bind(number, name, rest, approx[1:], approx[0])
            else:
                base = self.chain(number, sides, approx, None, strict=False)
        elif getattr(head, "func", None) == APPLY and head.args[2] == 0 and head.args[0].name not in self.functions:
            name, argument = head.args[0].name, head.args[1]
            if isinstance(argument, sp.Symbol) and rest[0].variants and len(rest[0].variants) == 1:
                self.functions[name] = (argument.name, rest[0].variants[0])
                self.mark(number, UNCHECKED, "defines a function")
            else:
                self.mark(number, UNCHECKED, f"{name} is not defined")
            base = self.chain(number, rest, approx[1:], None, strict=True)
        elif self._unknown_derivative(head):
            symbol, variable = self._unknown_derivative(head)
            solving = variable is not None  # dy/dx rather than v'
            self.dependent.add(symbol)
            value = rest[0].variants
            if value and len(value) == 1 and symbol not in free(value[0]) and symbol not in self.ambiguous:
                if variable is None:
                    names = free(value[0]) - {"C"}
                    variable = names.pop() if len(names) == 1 else None
                if variable:
                    self.rates[symbol] = (variable, value[0], solving)
            self.mark(number, UNCHECKED, f"names the derivative of {symbol}")
            base = self.chain(number, rest, approx[1:], None, strict=True)
        else:
            base = self.chain(number, sides, approx, None, strict=False)

        final = sides[-1]
        self.previous = (target, final if final.variants else None, base)
        return target

    def _unknown_derivative(self, head):
        """``(y, x)`` for dy/dx or y' where y has not been given."""
        if getattr(head, "func", None) == DERIV:
            body, variable, order = head.args
            if isinstance(body, sp.Symbol) and body.name not in self.definitions and order == 1:
                return body.name, variable.name
        if getattr(head, "func", None) == PRIMED and head.args[0].name not in self.definitions and head.args[1] == 1:
            return head.args[0].name, None
        return None

    # Values given to a symbol.

    def bind(self, number: int, name: str, rest: list[Side], approx: list[bool], rounded_first: bool):
        """``name = a = b ...``."""
        final = rest[-1]
        defining = next((s for s in rest if s.variants and any(free(v) for v in s.variants)), None)
        self.chain(number, rest, approx, None, strict=True)
        if final.variants is None:
            self.definitions.pop(name, None)
            self.values.pop(name, None)
            self.mark(number, UNCHECKED, final.error)
            return
        if any(isinstance(v, sp.MatrixBase) for v in final.variants):
            self.matrices.add(name)
            self.mark(number, UNCHECKED, "defines a matrix")
            return
        self._check_rate(number, name, final)
        if len(rest) == 1 and rounded_first and final.literal:
            self._check_rounding(number, name, final)

        constant = not any(free(v) for v in final.variants)
        if name in REUSED and not constant:
            # A new substitution replaces the old one.
            self.equations = [e for e in self.equations if not (e.definition and e.pairs[0][0] == sp.Symbol(name))]
        earlier = any(name in self._names(e) for e in self.equations)
        definition = defining.variants[0] if defining and len(defining.variants) == 1 else None
        if definition is not None and name not in free(definition):
            if not (earlier and not constant):
                self._define(name, definition)
            if not earlier:
                self.equations.append(Equation([(sp.Symbol(name), definition)], number, defining.decimal, True))

        rounded = rounded_first or any(approx)
        solved = earlier or (constant and definition is not None)
        if solved:
            if name not in self.answered:
                self.answered.add(name)
                self.values[name] = []
            self._record(name, final, number, rounded)
        elif constant:
            same_line = [v for v in self.values.get(name, []) if v.line == number]
            self.values[name] = same_line
            self.answered.discard(name)
            self._record(name, final, number, rounded)
        if solved:
            self.mark(number, UNCHECKED, "pending")
        elif len(rest) < 2:
            self.mark(number, UNCHECKED, "a given value or definition")

    def _define(self, name: str, expr):
        """Remember what a symbol stands for, unless it has stood for two different things."""
        old = self.definitions.get(name)
        if name in self.ambiguous:
            return
        # Elsewhere a second meaning (a curve, then its tangent, both y) makes calculus unclear.
        if old is not None and free(old) and free(expr) and name not in REUSED | {"I"}:
            try:
                same = _compare(old, expr, self.definitions, self.functions) == "yes"
            except Unchecked:
                same = False
            if not same:
                del self.definitions[name]
                self.ambiguous.add(name)
                self.dependent.add(name)
                return
        self.definitions[name] = expr

    def _record(self, name: str, side: Side, number: int, rounded: bool):
        approx = (side.unit or 0.0) if side.decimal or rounded else None
        for expr in side.variants:
            value = Value(expr, number, approx, side.literal)
            self.values.setdefault(name, []).append(value)
            self.stated.setdefault(name, []).append(value)

    def _check_rounding(self, number: int, name: str, side: Side):
        r"""``x \approx 2.02`` under ``x = \sqrt{...}`` must round from it, or from an earlier x."""
        values = self.stated.get(name, [])
        above = [v for v in values if v.line == number - 1]
        if len(above) != 1 or above[0].literal or free(above[0].expr):
            return
        matches = [self._same(side.variants[0], v.expr, rounded=True, unit=side.unit) for v in values]
        if True in matches:
            self.mark(number, PASSED)
            self.mark(number - 1, PASSED)
        elif None not in matches:
            self.mark(number, FAILED, f"does not round from the line above, {self.latex[number - 1]!r}")

    def _same(self, a, b, rounded: bool = False, unit: float | None = None) -> bool | None:
        """Whether two constant values agree; None if that cannot be told."""
        try:
            evaluator = Evaluator(functions=self.functions)
            return _close(evaluator.value(a, {}), evaluator.value(b, {}), rounded, unit, approx=rounded)
        except Unchecked:
            return None

    def _distinct(self, name: str) -> list[Value]:
        """The values of a symbol, counting a restated or rounded one once."""
        kept: list[Value] = []
        for value in self.values.get(name, []):
            rounded = value.approx is not None
            if free(value.expr) or not any(self._same(value.expr, k.expr, rounded, value.approx) for k in kept):
                kept.append(value)
        return kept

    def _check_rate(self, number: int, name: str, side: Side):
        """Check a value for v against an earlier dv = ... dx or dy/dx = ...."""
        if name not in self.rates or len(side.variants) != 1:
            return
        variable, rate, solving = self.rates[name]
        value = side.variants[0]
        # After dy/dx = ..., only a general solution (with + C) is surely the same y.
        if variable not in free(value) or solving and not free(value) & {"C", "c"}:
            return
        del self.rates[name]
        try:
            definitions = {k: v for k, v in self.definitions.items() if k not in (name, variable)}
            derivative = DERIV(value, sp.Symbol(variable), sp.Integer(1))
            verdict = _compare(derivative, rate, definitions, self.functions, rounded=side.decimal)
        except Unchecked as error:
            self.mark(number, UNCHECKED, str(error))
            return
        if verdict == "no":
            self.mark(number, FAILED, f"the derivative of {name} does not match the one stated earlier")
        elif verdict == "yes":
            self.mark(number, PASSED)

    def differential(self, number: int, sides: list[Side]):
        """Lines such as ``du = 2x dx``."""
        for left, right in zip(sides, sides[1:]):
            if left.variants is None or right.variants is None:
                self.mark(number, UNCHECKED, left.error or right.error)
                continue
            a, b = left.variants[0], right.variants[0]
            marks = {n[2:] for n in free(a) | free(b) if n.startswith("d:")}
            bases = [n for n in marks if n not in self.definitions]
            if len(bases) == 2:
                # du = e^x dx before u is known: remember it.
                for one, other in ((a, b), (b, a)):
                    if isinstance(one, sp.Symbol) and one.name.startswith("d:"):
                        name = one.name[2:]
                        over = [n[2:] for n in free(other) if n.startswith("d:")]
                        if len(over) == 1:
                            rate = other.xreplace({sp.Symbol("d:" + over[0]): sp.Integer(1)})
                            self.rates[name] = (over[0], rate, False)
                            break
            if len(marks) < 2 or len(bases) != 1:
                self.mark(number, UNCHECKED, "differentials of symbols that are not defined")
                continue
            base = bases[0]
            definitions = {k: v for k, v in self.definitions.items() if k != base}
            for name in marks - {base}:
                definitions["d:" + name] = (
                    DERIV(definitions[name], sp.Symbol(base), sp.Integer(1)) * sp.Symbol("d:" + base)
                )
            if any(base not in Evaluator(definitions).depends(definitions[n]) for n in marks - {base}):
                self.mark(number, UNCHECKED, "differentials of unrelated symbols")
                continue
            try:
                verdict = _compare(a, b, definitions, self.functions, rounded=left.decimal or right.decimal)
            except Unchecked as error:
                self.mark(number, UNCHECKED, str(error))
                continue
            if verdict == "no":
                self.mark(number, FAILED, "the differential does not match the substitution")
            else:
                self.mark(number, PASSED if verdict == "yes" else UNCHECKED)

    # Links of a chain.

    def chain(self, number: int, sides: list[Side], approx: list[bool], base, strict: bool):
        """Check neighbouring sides. ``strict`` means they follow a ``x =``."""
        if len(sides) < 2:
            return base
        strict = strict or len(sides) > 2
        anti = base is not None
        if not anti:
            evaluator = Evaluator(self.definitions)
            anti = any(evaluator.has_antiderivative(v) for s in sides if s.variants for v in s.variants)
        for left, right, rough in zip(sides, sides[1:], approx):
            if left.variants is None or right.variants is None:
                self.mark(number, UNCHECKED, left.error or right.error)
                continue
            try:
                base = self.link(number, left, right, rough, strict, anti, base)
            except Unchecked as error:
                self.mark(number, UNCHECKED, str(error))
        return base

    def link(self, number, left: Side, right: Side, rough, strict, anti, base):
        count = max(len(left.variants), len(right.variants))
        if len(left.variants) != len(right.variants):
            raise Unchecked("± on one side only")
        pairs = list(zip(left.variants, right.variants))
        rounded = rough or left.decimal or right.decimal
        unit = right.unit if right.unit is not None else left.unit
        operator = anti or any(_is_operator(e) for p in pairs for e in p)

        verdicts = []
        for a, b in pairs:
            definitions, used_base = {}, None
            if operator:
                definitions = {k: v for k, v in self.definitions.items() if free(v)}
                if anti:
                    used_base = base = self._base(a, b, base)
                    definitions.pop(used_base, None)
                self._guard(a, b, definitions, used_base)
            options = dict(base=used_base, rounded=rounded, unit=unit, approx=rough)
            verdicts.append(self._judge(a, b, definitions, options))

        if all(v == "yes" for v in verdicts):
            self.mark(number, PASSED)
            return base
        equation = Equation(pairs, number, rounded)
        if not all(v == "no" for v in verdicts):
            self.mark(number, UNCHECKED, "holds only for some values")
            if not operator:
                self.add_equation(equation)
            return base

        a, b = pairs[0]
        names = free(a) | free(b)
        constant = (not free(a), not free(b))
        if operator:
            if constant[0] != constant[1]:
                self.add_equation(equation)
            elif count > 1:
                self.mark(number, UNCHECKED, "± inside a calculus step")
            else:
                self.mark(number, FAILED, "the two sides are not equal")
        elif all(constant):
            if self._angle_units(pairs):
                self.mark(number, UNCHECKED, "degrees and radians are mixed")
            else:
                self.mark(number, FAILED, "the two sides are not equal")
        elif strict and self._single(names):
            # Putting values into a formula, which is not an equation to solve.
            current = {n: self.values[n][0].expr for n in names}
            verdict = _compare(a, b, current, self.functions, rounded=rounded, unit=unit, approx=rough)
            if verdict == "yes":
                self.mark(number, PASSED)
            elif verdict == "no" and a != 0 and b != 0 and not names & self.answered:
                self.mark(number, FAILED, "the two sides are not equal for the given values")
            else:
                self.add_equation(equation)
        elif strict and not any(constant) and free(a) == free(b) and count == 1:
            self.suspects.append((number, a, b))
            self.mark(number, UNCHECKED, "pending")
        else:
            self.add_equation(equation)
        return base

    def _judge(self, a, b, definitions, options) -> str:
        """Compare, allowing for log meaning base 10 and angles written in degrees."""
        verdict = _compare(a, b, definitions, self.functions, **options)
        if verdict != "yes" and (_any_node(a, LOG) or _any_node(b, LOG)):
            if _compare(a, b, definitions, self.functions, log_base=10, **options) == "yes":
                return "yes"
        angles = (*TRIG, sp.asin, sp.acos, sp.atan)
        if verdict == "no" and (_any_node(a, *angles) or _any_node(b, *angles)):
            if _compare(a, b, definitions, self.functions, degrees=True, **options) == "yes":
                raise Unchecked("holds only in degrees")
        return verdict

    def _angle_units(self, pairs) -> bool:
        evaluator = Evaluator(functions=self.functions)
        try:
            for a, b in pairs:
                x, y = evaluator.value(a, {}), evaluator.value(b, {})
                if isinstance(x, list) or isinstance(y, list) or x == 0 or y == 0:
                    return False
                ratio = abs(x / y)
                if any(_close(ratio, r, rounded=True) for r in (mp.pi / 180, 180 / mp.pi)):
                    return True
        except Unchecked:
            return False
        return False

    def _single(self, names: set[str]) -> bool:
        """Every name has exactly one number so far."""
        return bool(names) and all(
            len(self.values.get(n, [])) == 1 and not free(self.values[n][0].expr) for n in names
        )

    def _base(self, a, b, previous) -> str:
        """The variable to differentiate by when comparing antiderivatives."""
        found, seen = set(), set()
        pending = [a, b]
        while pending:
            for node in nodes(pending.pop()):
                if is_antiderivative(node):
                    found.add(node.limits[0][0].name)
                elif isinstance(node, sp.Symbol) and node.name in self.definitions and node.name not in seen:
                    seen.add(node.name)
                    pending.append(self.definitions[node.name])
        names = free(a) | free(b)

        def origin(name):
            if name in self.definitions and free(self.definitions[name]):
                return set().union(*(origin(n) for n in free(self.definitions[name]) if n != name))
            return {name}

        if len(found) == 1:
            variable = next(iter(found))
            roots = origin(variable)
            if len(roots) == 1 and roots != {variable} and (names - {variable}) & roots:
                return next(iter(roots))
            return variable
        if len(found) > 1:
            undefined = [v for v in found if v not in self.definitions]
            if len(undefined) == 1:
                return undefined[0]
            roots = set().union(*(origin(v) for v in found))
            if not undefined and len(roots) == 1:
                return roots.pop()
            raise Unchecked("integrals in variables that are not related")
        if previous:
            # After substituting back, compare in the variable the substitution came from.
            roots = origin(previous)
            if len(roots) == 1 and roots != {previous} and names & roots:
                return next(iter(roots))
            return previous
        raise Unchecked("unclear variable of integration")

    def _guard(self, a, b, definitions, base):
        """Refuse calculus on a symbol that depends on the variable in a way not given."""
        variables = {base} if base else set()
        for expr in (a, b):
            for node in nodes(expr):
                if getattr(node, "func", None) == DERIV:
                    variables.add(node.args[1].name)
                elif isinstance(node, sp.Integral):
                    variables.add(node.limits[0][0].name)
        if not variables:
            return
        unknown = (free(a) | free(b)) & (DEPENDENT | self.dependent) - variables - set(definitions)
        unknown -= {n for n in unknown if n in self.values and not any(free(v.expr) for v in self.values[n])}
        if unknown:
            raise Unchecked(f"{', '.join(sorted(unknown))} may depend on the variable")

    # Equations and the answers to them.

    def _names(self, equation: Equation) -> set[str]:
        """The symbols an equation needs values for."""
        return set().union(*(self._unknowns(side) for pair in equation.pairs for side in pair))

    def _unknowns(self, expr) -> set[str]:
        # In dy/dx or y', a y given as a function of x is not a value to be found.
        function = getattr(expr, "func", None)
        if function in (DERIV, PRIMED):
            body = expr.args[0]
            known = {n for n in free(body) if n in self.definitions and free(self.definitions[n])}
            inner = set().union(set(), *(free(self.definitions[n]) for n in known))
            if function == PRIMED:
                return (free(body) - known) | inner
            return (free(body) - known) | {expr.args[1].name}
        if isinstance(expr, sp.Basic) and any(getattr(n, "func", None) in (DERIV, PRIMED) for n in nodes(expr)):
            return set().union(*(self._unknowns(a) for a in expr.args))
        return free(expr)

    def _factor_case(self, equation: Equation) -> bool:
        """Whether this sets to zero one factor of an earlier ``... = 0``."""

        def zeroed(pairs):
            return [a if b == 0 else b for a, b in pairs if a == 0 or b == 0]

        factors = [
            f.base if f.is_Pow else f
            for earlier in self.equations
            for product in zeroed(earlier.pairs)
            if isinstance(product, sp.Mul)
            for f in product.args
        ]
        new = zeroed(equation.pairs)
        return len(new) == len(equation.pairs) and all(side in factors for side in new)

    def add_equation(self, equation: Equation):
        # A new equation in a symbol that was already solved starts a new problem or case,
        # unless it is a factor of the old one, whose answers must still satisfy that.
        solved = set() if self._factor_case(equation) else self._names(equation) & self.answered
        for name in solved:
            reference = self._reference(name)
            if reference and reference.line < equation.line:
                self.verify(reference)
                self.equations = [e for e in self.equations if name not in self._names(e)]
                self.answered.discard(name)
                self.values[name] = self.values[name][-1:]
        self.equations.append(equation)
        self.mark(equation.line, UNCHECKED, "pending")

    def _complete(self, equation: Equation, single: bool = False) -> bool:
        names = self._names(equation)
        return bool(names) and all(
            self.values.get(n) and (not single or len(self._distinct(n)) == 1) for n in names
        )

    def _reference(self, name: str) -> Equation | None:
        """The first equation in ``name`` whose symbols all have values."""
        latest = max((v.line for v in self.values.get(name, [])), default=-1)
        for definition in (False, True):
            for equation in self.equations:
                if equation.definition == definition and equation.line <= latest and name in self._names(equation):
                    if self._complete(equation, single=definition):
                        return equation
        return None

    def finish(self):
        """Substitute the answers found into the equations they should satisfy."""
        try:
            references = []
            for name in sorted(self.answered):
                reference = self._reference(name)
                if reference and reference not in references:
                    references.append(reference)
            # Every equation of a system stated before its solution must hold.
            for equation in self.equations:
                names = self._names(equation)
                if equation not in references and not equation.definition and len(names) > 1 and names & self.answered:
                    if self._complete(equation, single=True):
                        if all(self.values[n][0].line > equation.line for n in names):
                            references.append(equation)
            for equation in references:
                self.verify(equation)
            for equation in self.equations:
                if equation not in references and self._complete(equation, single=True):
                    if self._try(equation, {n: self.values[n][0] for n in self._names(equation)}):
                        self.mark(equation.line, PASSED)
            self._symbolic_answers()
            self._resolve_suspects()
        except Exception as error:
            self.mark(len(self.marks) - 1, UNCHECKED, f"answers could not be checked ({type(error).__name__})")
        self.answered, self.equations, self.suspects = set(), [], []

    def verify(self, equation: Equation):
        """Every value of every symbol must satisfy the equation with some values of the others."""
        names = sorted(self._names(equation))
        if not all(self.values.get(n) for n in names):
            return
        combinations = self._combinations(names)
        if len(combinations) > 64:
            return
        results = [self._try(equation, c) for c in combinations]
        cannot = (
            self.rejects
            or any(
                _any_node(e, sp.Abs, sp.log, LOG) or any(n.is_Pow and not n.exp.is_Integer or
                n.is_Pow and n.exp.is_negative and free(n.base) for n in nodes(e))
                for pair in equation.pairs for e in pair
            )
        )
        failed = False
        for name in names:
            values = self.values[name]
            good = []
            for value in values:
                outcomes = [r for c, r in zip(combinations, results) if c[name] is value]
                good.append(True if True in outcomes else None if None in outcomes else False)
                if good[-1] is True and not free(value.expr):
                    self.verified.setdefault(name, []).append(value)
            for value, outcome in zip(values, good):
                if outcome is not False:
                    continue
                if self._restated(name, value):
                    self.mark(value.line, PASSED)  # a root found earlier, stated again
                    continue
                if cannot and True in good:
                    self.mark(value.line, UNCHECKED, "may be an extraneous root")
                    continue
                failed = True
                if len(values) > 1:
                    line, shown = value.line, name
                else:
                    involved = [(v.line, n) for c in combinations if c[name] is value for n, v in c.items()]
                    line, shown = max(involved)
                stated = next((c for c in combinations if c[name] is value))[shown]
                self.mark(line, FAILED, f"{shown} = {self._show(stated.expr)} does not satisfy "
                                        f"the equation {self.latex[equation.line]!r}")
        if not failed and True in results:
            self.mark(equation.line, PASSED)
            for name in names:
                for value in self.values[name]:
                    if any(r for c, r in zip(combinations, results) if c[name] is value):
                        self.mark(value.line, PASSED)

    def _restated(self, name: str, value: Value) -> bool:
        """Whether an earlier line gave the same number and it satisfied its equation."""
        rounded = value.approx is not None
        return any(
            v.line < value.line and self._same(value.expr, v.expr, rounded, value.approx)
            for v in self.verified.get(name, [])
        )

    def _combinations(self, names: list[str]) -> list[dict]:
        """Ways of choosing one value for each name, at most one more than 64."""
        chosen = itertools.product(*(self.values[n] for n in names))
        return [dict(zip(names, c)) for c in itertools.islice(chosen, 65)]

    def _show(self, expr) -> str:
        return str(expr) if len(str(expr)) <= 60 else "the stated value"

    def _try(self, equation: Equation, chosen: dict) -> bool | None:
        """Whether the equation holds with these values; None if that cannot be told."""
        try:
            outcome = self._holds(equation, chosen)
            if outcome:
                return True
            if any(_any_node(e, LOG) for p in equation.pairs for e in p):
                if self._holds(equation, chosen, log_base=10):
                    return True
            if self._holds(equation, chosen, degrees=True):
                return None
            # An angle given in degrees without the degree sign.
            if any(_any_node(e, *TRIG) for p in equation.pairs for e in p):
                for name, value in chosen.items():
                    turned = Value(value.expr * sp.pi / 180, value.line, value.approx)
                    if self._holds(equation, {**chosen, name: turned}):
                        return None
            return False
        except Unchecked:
            return None

    def _holds(self, equation: Equation, chosen: dict, log_base=None, degrees=False) -> bool:
        definitions = {k: v for k, v in self.definitions.items() if k not in chosen}
        evaluator = Evaluator(definitions, self.functions, log_base=log_base, degrees=degrees)
        point = {}
        for _ in range(len(chosen)):
            for name, value in chosen.items():
                if name not in point and free(value.expr) <= set(point):
                    point[name] = evaluator.number(value.expr, point)
        if len(point) != len(chosen):
            raise Unchecked("values given in terms of each other")
        rounded = equation.rounded or any(v.approx is not None for v in chosen.values())
        unreadable = False
        for a, b in equation.pairs:
            try:
                if _close(evaluator.value(a, point), evaluator.value(b, point), loose=_loose(a, b)):
                    return True
                for name, value in chosen.items():
                    if value.approx is None:
                        continue
                    # A rounded value: the error must be within what changing its last place makes.
                    step = mp.mpf(value.approx) or abs(point[name]) * mp.mpf("0.01")

                    def gap(x):
                        at = {**point, name: x}
                        return evaluator.number(a, at) - evaluator.number(b, at)

                    here = point[name]
                    if abs(gap(here)) <= max(abs(gap(here + step) - gap(here)), abs(gap(here - step) - gap(here))):
                        return True
                if rounded and _close(evaluator.value(a, point), evaluator.value(b, point), rounded=True):
                    return True
            except Undefined:
                unreadable = True
        if unreadable:
            raise Undefined("not defined at this value")
        return False

    def _symbolic_answers(self):
        """Answers in terms of letters with no values, such as a rearranged formula."""
        for name in self.answered:
            for value in self.values.get(name, []):
                if all(self.values.get(n) for n in free(value.expr)):
                    continue
                for equation in self.equations:
                    if equation.line >= value.line or name not in self._names(equation):
                        continue
                    definitions = {name: value.expr}
                    try:
                        if any(_compare(a, b, definitions, self.functions, rounded=equation.rounded) == "yes"
                               for a, b in equation.pairs):
                            self.mark(value.line, PASSED)
                            self.mark(equation.line, PASSED)
                            break
                    except Unchecked:
                        continue

    def _resolve_suspects(self):
        """A step that holds at no random point passes only as an equation the answers satisfy."""
        for number, a, b in self.suspects:
            equation = Equation([(a, b)], number, False)
            if self._complete(equation):
                combinations = self._combinations(sorted(self._names(equation)))
                outcomes = [self._try(equation, c) for c in combinations]
                if all(o is not False for o in outcomes):
                    continue
            self.mark(number, FAILED, "the two sides are not equal")
