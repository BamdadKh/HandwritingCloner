"""Turn the parse tree of :mod:`handwriting.maths.parse` into SymPy expressions.

Expressions are built node by node; no string is ever evaluated. Operators that
could be slow or lossy to work out (derivatives, limits, sums and so on) are kept
as opaque functions, which :mod:`.numeric` evaluates. Anything ambiguous raises
:class:`Unchecked` instead of being guessed at.
"""

import sympy as sp

from ..maths.parse import Accent, Delim, Frac, Matrix, Row, Scripts, Space, Sqrt, Sym, Text


class Unchecked(Exception):
    """This cannot be checked. It says nothing about whether it is right."""


DERIV = sp.Function("Deriv")  # body, variable, order
LIMIT = sp.Function("Limit")  # body, variable, point, side (-1, 0 or 1)
TOTAL = sp.Function("Total")  # term, variable, from, to
PRODUCT = sp.Function("Product")  # term, variable, from, to
BETWEEN = sp.Function("Between")  # body, variable, from, to
APPLY = sp.Function("Apply")  # function name, argument, number of primes
PRIMED = sp.Function("Primed")  # symbol, number of primes
LOG = sp.Function("Log")  # base left to the reader: e or 10
FACTORIAL = sp.Function("Factorial")

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "ln": sp.log, "log": LOG, "exp": None, "det": None,
}
INVERSES = {
    "sin": sp.asin, "cos": sp.acos, "tan": sp.atan,
    "sinh": sp.asinh, "cosh": sp.acosh, "tanh": sp.atanh,
}
FUNCTION_LETTERS = {"f", "g", "h", "F", "G"}
ADDITIVE = {"+", "−", "±", "∓"}
PRIME = "′"
MAX_EXPONENT = 1000


def text_of(node) -> str | None:
    """The symbol a node is, looking through scripts."""
    if isinstance(node, Scripts):
        node = node.base
    return node.text if isinstance(node, Sym) else None


def plain(node) -> str | None:
    """The symbol a node is, if it has no scripts."""
    return node.text if isinstance(node, Sym) else None


def as_items(node) -> list:
    if node is None:
        return []
    return node.items if isinstance(node, Row) else [node]


def unwrap(node):
    r"""A one-item group is that item, as after ``\mathrm{d}``."""
    while isinstance(node, Row) and len(node.items) == 1:
        node = node.items[0]
    return node


def children(node) -> list:
    if isinstance(node, Row):
        return node.items
    if isinstance(node, Scripts):
        return [n for n in (node.base, node.sup, node.sub) if n is not None]
    if isinstance(node, Frac):
        return [node.num, node.den]
    if isinstance(node, Sqrt):
        return [n for n in (node.body, node.index) if n is not None]
    if isinstance(node, (Delim, Accent)):
        return [node.body]
    if isinstance(node, Matrix):
        return [cell for row in node.rows for cell in row]
    return []


def walk(node):
    yield node
    for child in children(node):
        yield from walk(child)


def is_letter(text: str | None) -> bool:
    return bool(text) and len(text) == 1 and text.isalpha()


def is_digit(text: str | None) -> bool:
    return bool(text) and len(text) == 1 and (text in "0123456789.")


def label(node) -> str:
    """A subscript as part of a symbol's name."""
    if isinstance(node, Sym):
        return node.text
    if isinstance(node, Text):
        return node.text.strip()
    if isinstance(node, Row):
        return "".join(label(n) for n in node.items)
    raise Unchecked("subscript too complex")


def differential_at(items: list, i: int) -> str | None:
    """The variable of a differential ``d x`` starting at ``items[i]``."""
    if i + 1 >= len(items) or plain(unwrap(items[i])) != "d":
        return None
    after = items[i + 1]
    name = text_of(after)
    if not is_letter(name):
        return None
    if isinstance(after, Scripts):
        if after.sup is not None:
            return None
        name += "_" + label(after.sub)
    return name


def number(value) -> bool:
    return isinstance(value, sp.Expr) and value.is_Rational


def power(base, exponent):
    """``base ** exponent``, left unevaluated so huge numbers are never computed."""
    if isinstance(base, sp.MatrixBase):
        if exponent in (sp.Integer(-1), sp.Integer(2), sp.Integer(3)) and base.is_square:
            if exponent == -1:
                if base.det() == 0:
                    raise Unchecked("singular matrix")
                return base.inv()
            return base**exponent
        raise Unchecked("matrix power")
    if number(exponent) and abs(exponent) > MAX_EXPONENT:
        raise Unchecked("exponent too large")
    if number(base) and number(exponent) and exponent.is_Integer and abs(exponent) <= 50 and abs(base.p) < 10**9:
        if base == 0 and exponent < 0:
            raise Unchecked("division by zero")
        return base**exponent
    return sp.Pow(base, exponent, evaluate=False)


class Converter:
    """Builds expressions. ``sign`` picks the branch of ``\\pm``."""

    def __init__(self, sign: int = 1, differentials: bool = False, functions=(), variable: str | None = None):
        self.sign = sign
        self.differentials = differentials
        self.functions = set(functions)
        self.variable = variable  # what an evaluation bracket [..]_a^b refers to
        self.bound: set[str] = set()

    # Sums and products of factors.

    def convert(self, items: list):
        items = self._clean(items)
        if not items:
            raise Unchecked("empty expression")
        total, i = None, 0
        while i < len(items):
            sign, signed = 1, False
            while i < len(items) and plain(items[i]) in ADDITIVE:
                op = items[i].text
                sign *= {"+": 1, "−": -1, "±": self.sign, "∓": -self.sign}[op]
                i, signed = i + 1, True
            if total is not None and not signed:
                raise Unchecked("terms could not be separated")
            term, i = self.term(items, i)
            term = term if sign == 1 else -term
            total = term if total is None else self._combine(total, term, "+")
        return total

    def _clean(self, items: list) -> list:
        """Drop spaces, refusing ones that look like they set off a unit."""
        for i, item in enumerate(items):
            if isinstance(item, Space) and item.width > 0 and 0 < i < len(items) - 1:
                before, after = items[i - 1], items[i + 1]
                name = text_of(after)
                if is_digit(text_of(before)) and (is_digit(name) or (is_letter(name) and name not in "deπ")):
                    if differential_at(items, i + 1) is None:
                        raise Unchecked("a space after a number may mean a unit")
        return [n for n in items if not isinstance(n, Space) and not (isinstance(n, Row) and not n.items)]

    def _combine(self, a, b, op):
        try:
            if op == "+":
                return a + b
            if op == "*":
                return a * b
            if isinstance(b, sp.MatrixBase):
                raise Unchecked("division by a matrix")
            return a * power(b, sp.Integer(-1))
        except (TypeError, ValueError, sp.matrices.exceptions.ShapeError):
            raise Unchecked("shapes or types do not combine") from None

    def term(self, items: list, i: int):
        value, i = self.factor(items, i)
        while i < len(items):
            op = plain(items[i])
            if op in ADDITIVE:
                break
            if op in ("·", "×"):
                other, i = self.factor(items, i + 1)
                value = self._combine(value, other, "*")
            elif op in ("÷", "/"):
                other, i = self.factor(items, i + 1)
                if i < len(items) and plain(items[i]) not in ADDITIVE | {"·", "×"}:
                    raise Unchecked("unclear what the slash divides by")
                value = self._combine(value, other, "/")
            else:
                if is_digit(text_of(items[i])) or (isinstance(items[i], Frac) and is_digit(text_of(items[i - 1]))
                                                   and self._numeric_frac(items[i])):
                    raise Unchecked("mixed number or broken number")
                other, i = self.factor(items, i)
                value = self._combine(value, other, "*")
        return value, i

    def _numeric_frac(self, node: Frac) -> bool:
        return all(is_digit(text_of(n)) for part in (node.num, node.den) for n in as_items(part))

    def factor(self, items: list, i: int):
        if i >= len(items):
            raise Unchecked("something is missing")
        found = self.operator(items, i)
        if found:
            return found
        if plain(items[i]) in ("−", "+", "±", "∓"):
            sign = {"+": 1, "−": -1, "±": self.sign, "∓": -self.sign}[items[i].text]
            value, i = self.factor(items, i + 1)
            return (value if sign == 1 else -value), i
        value, i = self.primary(items, i)
        while i < len(items) and plain(items[i]) in ("!", PRIME):
            if items[i].text == PRIME:
                raise Unchecked("prime on an expression")
            value, i = FACTORIAL(value), i + 1
        return value, i

    # One factor.

    def primary(self, items: list, i: int):
        node = items[i]
        scripts = node if isinstance(node, Scripts) else None
        base = unwrap(scripts.base) if scripts else node

        if isinstance(base, Sym):
            if is_digit(base.text):
                return self.number(items, i)
            if base.kind == "open" or base.text == "|":
                inner, close, i = self.bracket(items, i)
                return self.bracketed(inner, base.text, close), i
            if base.kind == "func":
                return self.function(items, i)
            if base.kind == "big":
                return self.big(items, i)
            if base.text == "∞":
                return self.scripted(sp.oo, scripts), i + 1
            if is_letter(base.text):
                return self.letter(items, i)
            raise Unchecked(f"symbol {base.text!r}")
        if scripts and isinstance(base, Delim) and base.left in ("[", "") and scripts.sub is not None:
            return self.between(base.body, scripts), i + 1
        return self.scripted(self.group(base), scripts), i + 1

    def group(self, node):
        if isinstance(node, Row):
            return self.convert(node.items)
        if isinstance(node, Frac):
            derivative = self.derivative_parts(node)
            if derivative:
                variable, order, body = derivative
                return self.derivative(body, variable, order)
            return self._combine(self.convert(as_items(node.num)), self.convert(as_items(node.den)), "/")
        if isinstance(node, Sqrt):
            index = self.convert(as_items(node.index)) if node.index is not None else sp.Integer(2)
            return power(self.convert(as_items(node.body)), self._combine(sp.Integer(1), index, "/"))
        if isinstance(node, Delim):
            body = unwrap(node.body)
            if isinstance(body, Matrix):
                matrix = self.matrix(body)
                if node.left == "|" and node.right == "|":
                    return self.determinant(matrix)
                return matrix
            if node.left == "|" and node.right == "|":
                return sp.Abs(self.convert(as_items(node.body)))
            if (node.left, node.right) in (("(", ")"), ("[", "]")):
                return self.convert(as_items(node.body))
            raise Unchecked("unsupported brackets")
        if isinstance(node, Matrix):
            if node.left == "{" or node.align_left:
                raise Unchecked("cases or aligned block")
            matrix = self.matrix(node)
            return self.determinant(matrix) if node.left == "|" else matrix
        if isinstance(node, Text):
            raise Unchecked("words or units inside the math")
        if isinstance(node, Accent):
            raise Unchecked("vector or accented symbol")
        if isinstance(node, Sym):
            return self.convert([node])
        raise Unchecked("unsupported node")

    def matrix(self, node: Matrix):
        if not node.rows or len(node.rows) > 4 or len({len(r) for r in node.rows}) != 1 or len(node.rows[0]) > 4:
            raise Unchecked("matrix shape")
        rows = [[self.convert(cell.items) for cell in row] for row in node.rows]
        if any(isinstance(v, sp.MatrixBase) for row in rows for v in row):
            raise Unchecked("nested matrix")
        return sp.ImmutableMatrix(rows)

    def determinant(self, matrix):
        if not isinstance(matrix, sp.MatrixBase) or not matrix.is_square:
            raise Unchecked("determinant of a non-square matrix")
        return matrix.det(method="berkowitz")

    def exponent(self, value, sup):
        """Apply a superscript: a power, degrees or a transpose."""
        mark = plain(unwrap(sup))
        if mark in ("∘", "°"):
            return value * sp.pi / 180
        if mark == "T" and isinstance(value, sp.MatrixBase):
            return value.T
        if mark == PRIME or any(plain(n) == PRIME for n in walk(sup)):
            raise Unchecked("prime on an expression")
        return power(value, self.convert(as_items(sup)))

    def scripted(self, value, scripts):
        if scripts is None:
            return value
        if scripts.sub is not None:
            raise Unchecked("subscript on an expression")
        return self.exponent(value, scripts.sup)

    def number(self, items: list, i: int):
        digits = ""
        sup = None
        while i < len(items) and is_digit(text_of(items[i])):
            node = items[i]
            digits += text_of(node)
            i += 1
            if isinstance(node, Scripts):
                if node.sub is not None:
                    raise Unchecked("subscript on a number")
                sup = node.sup
                break
        if digits.count(".") > 1 or digits == "." or len(digits) > 30:
            raise Unchecked(f"number {digits!r}")
        value = sp.Rational(digits)
        return (value if sup is None else self.exponent(value, sup)), i

    def letter(self, items: list, i: int):
        node = items[i]
        scripts = node if isinstance(node, Scripts) else None
        name = text_of(node)
        sub, sup = (scripts.sub, scripts.sup) if scripts else (None, None)
        i += 1

        if self.differentials and name == "d" and scripts is None:
            variable = differential_at(items, i - 1)
            if variable:
                return sp.Symbol("d:" + variable), i + 1
        if name == "Δ" and scripts is None and i < len(items) and is_letter(text_of(items[i])):
            node = items[i]
            scripts = node if isinstance(node, Scripts) else None
            name += text_of(node)
            sub, sup = (scripts.sub, scripts.sup) if scripts else (None, None)
            i += 1
        if sub is not None:
            name += "_" + label(sub)

        primes = 0
        if sup is not None and all(plain(n) == PRIME for n in as_items(sup)):
            primes, sup = len(as_items(sup)), None
        while sup is None and i < len(items) and text_of(items[i]) == PRIME:
            if isinstance(items[i], Scripts):
                sup = items[i].sup
            primes, i = primes + 1, i + 1

        called = i < len(items) and (plain(items[i]) == "(" or (isinstance(items[i], Delim) and items[i].left == "("))
        if called and sup is None and (name in self.functions or name in FUNCTION_LETTERS):
            argument, trailing, i = self.enclosed(items, i)
            value = APPLY(sp.Symbol(name), argument, sp.Integer(primes))
            return (value if trailing is None else self.exponent(value, trailing)), i

        if primes:
            value = PRIMED(sp.Symbol(name), sp.Integer(primes))
        elif name == "e":
            value = sp.E
        elif name == "π":
            value = sp.pi
        elif name == "i" and "i" not in self.bound:
            raise Unchecked("i may be the imaginary unit")
        else:
            value = sp.Symbol(name)
        return (value if sup is None else self.exponent(value, sup)), i

    def bracket(self, items: list, i: int):
        """The items between a bracket and its partner, the closing node and the next index."""
        left = text_of(items[i])
        if isinstance(items[i], Scripts):
            raise Unchecked("scripts on an opening bracket")
        right = {"(": ")", "[": "]", "|": "|"}.get(left)
        if right is None:
            raise Unchecked(f"bracket {left!r}")
        depth = 0
        for j in range(i + 1, len(items)):
            symbol = text_of(items[j])
            if symbol == right and depth == 0:
                return items[i + 1 : j], items[j], j + 1
            if left != "|":
                depth += symbol == left
                depth -= symbol == right
        raise Unchecked("unmatched bracket")

    def bracketed(self, inner: list, left: str, close):
        scripts = close if isinstance(close, Scripts) else None
        if scripts and scripts.sub is not None and left == "[":
            return self.between(Row(inner), scripts)
        value = self.convert(inner)
        if left == "|":
            value = sp.Abs(value)
        return self.scripted(value, scripts)

    def enclosed(self, items: list, i: int):
        """A bracketed argument, with any power on the closing bracket kept apart."""
        node = items[i]
        if isinstance(node, Sym):
            inner, close, i = self.bracket(items, i)
            value = self.convert(inner)
            if node.text == "|":
                value = sp.Abs(value)
        else:
            close, i = node, i + 1
            value = self.group(node.base if isinstance(node, Scripts) else node)
        if isinstance(close, Scripts):
            if close.sub is not None:
                raise Unchecked("subscript on a bracket")
            return value, close.sup, i
        return value, None, i

    def argument(self, items: list, i: int):
        """What a function name applies to: a bracket, or the run of simple factors after it."""
        if i >= len(items):
            raise Unchecked("function without an argument")
        node = items[i]
        base = unwrap(node.base) if isinstance(node, Scripts) else node
        if isinstance(base, (Delim, Row, Frac, Sqrt)) or plain(node) in ("(", "[", "|"):
            return self.enclosed(items, i)
        if isinstance(base, Sym) and base.kind == "func":
            value, i = self.function(items, i)
            return value, None, i
        value = None
        while i < len(items):
            node = items[i]
            name = text_of(node)
            if is_digit(name):
                part, i = self.number(items, i)
            elif is_letter(name) and not (name == "e" and isinstance(node, Scripts)):
                if differential_at(items, i):
                    break
                part, i = self.letter(items, i)
            else:
                break
            value = part if value is None else value * part
        if value is None:
            raise Unchecked("unclear function argument")
        return value, None, i

    def function(self, items: list, i: int):
        node = items[i]
        scripts = node if isinstance(node, Scripts) else None
        name = text_of(node)
        if name == "lim":
            return self.limit(items, i)
        if name not in FUNCTIONS:
            raise Unchecked(f"function {name}")
        sup, sub = (scripts.sup, scripts.sub) if scripts else (None, None)
        if sub is not None and name != "log":
            raise Unchecked(f"subscript on {name}")
        argument, trailing, i = self.argument(items, i + 1)

        function = FUNCTIONS[name]
        if sup is not None and [plain(n) for n in as_items(sup)] == ["−", "1"]:
            if name not in INVERSES:
                raise Unchecked(f"inverse of {name}")
            function, sup = INVERSES[name], None
        if name == "det":
            value = self.determinant(argument)
        elif isinstance(argument, sp.MatrixBase):
            raise Unchecked("function of a matrix")
        elif name == "exp":
            value = power(sp.E, argument)
        elif sub is not None:
            value = sp.log(argument) / sp.log(self.convert(as_items(sub)))
        else:
            value = function(argument)
        if sup is not None:
            value = self.exponent(value, sup)
        if trailing is not None:
            value = self.exponent(value, trailing)
        return value, i

    # Calculus.

    def big(self, items: list, i: int):
        node = items[i]
        scripts = node if isinstance(node, Scripts) else None
        symbol = text_of(node)
        if symbol == "∫":
            return self.integral(items, i)
        if symbol not in ("∑", "∏") or not scripts or scripts.sub is None or scripts.sup is None:
            raise Unchecked(f"{symbol} without limits")
        lower = as_items(scripts.sub)
        if len(lower) < 3 or plain(lower[1]) != "=" or not is_letter(plain(lower[0])):
            raise Unchecked("sum limits")
        variable = lower[0].text
        start = self.convert(lower[2:])
        stop = self.convert(as_items(scripts.sup))
        body, i = self.operand(items, i + 1, variable)
        kind = TOTAL if symbol == "∑" else PRODUCT
        return kind(body, sp.Symbol(variable), start, stop), i

    def operand(self, items: list, i: int, variable: str):
        """The term a sum or limit applies to, refusing it if a later term uses the variable too."""
        outer = set(self.bound)
        self.bound.add(variable)
        body, end = self.term(items, i)
        self.bound = outer
        bracketed = plain(items[i]) in ("(", "[") or isinstance(items[i], Delim)
        for node in [] if bracketed else items[end:]:
            if self._binds(node, variable):
                break  # a later sum or limit has its own
            if any(text_of(n) == variable for n in walk(node)):
                raise Unchecked("unclear where the sum or limit ends")
        return body, end

    def _binds(self, node, variable: str) -> bool:
        """Whether this is a sum, product or limit over ``variable``."""
        if not isinstance(node, Scripts) or text_of(node) not in ("∑", "∏", "lim"):
            return False
        lower = as_items(node.sub)
        return bool(lower) and plain(lower[0]) == variable

    def limit(self, items: list, i: int):
        node = items[i]
        lower = as_items(node.sub) if isinstance(node, Scripts) else []
        if len(lower) < 3 or plain(lower[1]) != "→" or not is_letter(plain(lower[0])):
            raise Unchecked("limit without a variable and point")
        variable, target, side = lower[0].text, lower[2:], 0
        last = target[-1]
        if isinstance(last, Scripts) and plain(unwrap(last.sup)) in ("+", "−") and last.sub is None:
            side = 1 if plain(unwrap(last.sup)) == "+" else -1
            target = target[:-1] + [last.base]
        point = self.convert(target)
        body, i = self.operand(items, i + 1, variable)
        return LIMIT(body, sp.Symbol(variable), point, sp.Integer(side)), i

    def integral(self, items: list, i: int):
        node = items[i]
        scripts = node if isinstance(node, Scripts) else None
        depth, found = 0, None
        for j in range(i + 1, len(items)):
            if text_of(items[j]) == "∫":
                depth += 1
            elif differential_at(items, j):
                if depth == 0:
                    found = j
                    break
                depth -= 1
            elif depth == 0 and isinstance(items[j], Frac):
                numerator = as_items(items[j].num)
                k = next((k for k in range(len(numerator)) if differential_at(numerator, k)), None)
                if k is not None:
                    # \int \frac{x dx}{...}: take the differential out of the numerator.
                    variable = differential_at(numerator, k)
                    rest = [n for n in numerator[:k] + numerator[k + 2 :] if not isinstance(n, Space)]
                    fraction = Frac(Row(rest or [Sym("1")]), items[j].den)
                    integrand = items[i + 1 : j] + [fraction]
                    return self.integrate(integrand, variable, scripts), j + 1
        if found is None:
            raise Unchecked("integral without dx")
        variable = differential_at(items, found)
        return self.integrate(items[i + 1 : found] or [Sym("1")], variable, scripts), found + 2

    def integrate(self, integrand: list, variable: str, scripts):
        outer = set(self.bound)
        self.bound.add(variable)
        body = self.convert(integrand)
        self.bound = outer
        if isinstance(body, sp.MatrixBase):
            raise Unchecked("integral of a matrix")
        symbol = sp.Symbol(variable)
        if scripts is None or (scripts.sub is None and scripts.sup is None):
            return sp.Integral(body, symbol)
        if scripts.sub is None or scripts.sup is None:
            raise Unchecked("integral with one limit")
        return sp.Integral(body, (symbol, self.convert(as_items(scripts.sub)), self.convert(as_items(scripts.sup))))

    def between(self, body, scripts):
        """``[F]_a^b``: F at b minus F at a."""
        if scripts.sup is None:
            raise Unchecked("evaluation bracket with one limit")
        value = self.convert(as_items(body))
        lower = as_items(scripts.sub)
        variable = self.variable
        if len(lower) > 2 and is_letter(plain(lower[0])) and plain(lower[1]) == "=":
            variable, lower = lower[0].text, lower[2:]
        if variable is None:
            names = sorted(str(s) for s in value.free_symbols)
            if len(names) != 1:
                raise Unchecked("unclear which variable the limits are for")
            variable = names[0]
        return BETWEEN(value, sp.Symbol(variable), self.convert(lower), self.convert(as_items(scripts.sup)))

    def derivative_parts(self, node: Frac):
        """``(variable, order, body)`` if the fraction is d.../dx, else None.

        ``body`` is empty for the operator d/dx, which applies to what follows.
        """
        num, den = as_items(node.num), as_items(node.den)
        den = [n for n in den if not isinstance(n, Space)]
        if len(den) != 2 or not num:
            return None
        mark = plain(unwrap(den[0]))
        if mark not in ("d", "∂") or not is_letter(text_of(den[1])):
            return None
        head = num[0]
        if plain(unwrap(head.base if isinstance(head, Scripts) else head)) != mark:
            return None
        order = 1
        if isinstance(head, Scripts):
            order_text = "".join(label(n) for n in as_items(head.sup))
            if head.sub is not None or order_text not in ("2", "3"):
                raise Unchecked("order of derivative")
            order = int(order_text)
        variable = den[1]
        if isinstance(variable, Scripts):
            if variable.sup is not None and "".join(label(n) for n in as_items(variable.sup)) != str(order):
                raise Unchecked("order of derivative")
        name = text_of(variable)
        if isinstance(variable, Scripts) and variable.sub is not None:
            name += "_" + label(variable.sub)
        return name, order, num[1:]

    def derivative(self, body: list, variable: str, order: int):
        if not body:
            raise Unchecked("d/dx with nothing to apply to")
        return DERIV(self.convert(body), sp.Symbol(variable), sp.Integer(order))

    def operator(self, items: list, i: int):
        """``d/dx`` applied to what follows, or None if the item is something else."""
        node = items[i]
        if not isinstance(node, Frac):
            return None
        parts = self.derivative_parts(node)
        if not parts or parts[2]:
            return None
        variable, order, _ = parts
        if i + 1 >= len(items):
            raise Unchecked("d/dx with nothing to apply to")
        after = items[i + 1]
        if plain(after) in ("(", "[") or isinstance(after.base if isinstance(after, Scripts) else after, Delim):
            body, trailing, end = self.enclosed(items, i + 1)
            if trailing is not None:
                body = self.exponent(body, trailing)
            if end < len(items) and plain(items[end]) not in ADDITIVE | {"·"}:
                raise Unchecked("unclear how far d/dx reaches")
        else:
            body, end = self.term(items, i + 1)
        return DERIV(body, sp.Symbol(variable), sp.Integer(order)), end
