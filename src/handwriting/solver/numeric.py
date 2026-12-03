"""Numeric values of the expressions built by :mod:`.convert`.

SymPy only holds the expression; the arithmetic is done here with mpmath, so
that every step can be bounded in time and size. Nothing calls ``simplify``,
``integrate`` or ``limit``.
"""

import time

import mpmath as mp
import sympy as sp

from .convert import APPLY, BETWEEN, DERIV, FACTORIAL, LIMIT, LOG, PRIMED, PRODUCT, TOTAL, Unchecked


class Undefined(Unchecked):
    """No reliable real value at this point."""


def _is(expr, function) -> bool:
    return getattr(expr, "func", None) == function


def free(expr) -> set[str]:
    """Names an expression depends on. Bound variables of integrals and sums do not count."""
    if isinstance(expr, sp.MatrixBase):
        return set().union(*(free(v) for v in expr))
    if isinstance(expr, sp.Symbol):
        return {expr.name}
    if isinstance(expr, sp.Integral):
        limits = expr.limits[0]
        if len(limits) == 1:
            return free(expr.function) | {limits[0].name}
        return (free(expr.function) - {limits[0].name}) | free(limits[1]) | free(limits[2])
    if _is(expr, LIMIT):
        body, variable, point, _ = expr.args
        return (free(body) - {variable.name}) | free(point)
    if _is(expr, TOTAL) or _is(expr, PRODUCT) or _is(expr, BETWEEN):
        body, variable, start, stop = expr.args
        return (free(body) - {variable.name}) | free(start) | free(stop)
    if _is(expr, APPLY):
        return free(expr.args[1])
    return set().union(*(free(a) for a in expr.args))


def nodes(expr):
    if isinstance(expr, sp.MatrixBase):
        for value in expr:
            yield from nodes(value)
        return
    yield expr
    for arg in expr.args:
        yield from nodes(arg)


def is_antiderivative(node) -> bool:
    return isinstance(node, sp.Integral) and len(node.limits[0]) == 1


class Evaluator:
    """Values at a point, using ``definitions`` for names the point does not give.

    ``functions`` maps a name such as f to ``(variable, expression)``.
    """

    def __init__(self, definitions=None, functions=None, seconds: float = 2.0, log_base=None, degrees: bool = False):
        self.definitions = definitions or {}
        self.functions = functions or {}
        self.deadline = time.monotonic() + seconds
        self.log_base = log_base
        self.degrees = degrees
        self.depth = 0

    def value(self, expr, point: dict):
        """A number, or a list of numbers for a matrix."""
        if isinstance(expr, sp.MatrixBase):
            return [self.number(v, point) for v in expr]
        return self.number(expr, point)

    def number(self, expr, point: dict):
        if time.monotonic() > self.deadline:
            raise Unchecked("took too long")
        self.depth += 1
        try:
            if self.depth > 150:
                raise Unchecked("definitions go round in a circle")
            result = self._number(expr, point)
        except (ZeroDivisionError, OverflowError, ValueError, TypeError, mp.libmp.NoConvergence):
            raise Undefined("no value here") from None
        finally:
            self.depth -= 1
        if isinstance(result, mp.mpc):
            if abs(result.imag) > mp.mpf(10) ** -15 * (1 + abs(result.real)):
                raise Undefined("complex value")
            result = result.real
        if mp.isnan(result):
            raise Undefined("no value here")
        return result

    def _number(self, expr, point):
        if isinstance(expr, sp.Symbol):
            if expr.name in point:
                return point[expr.name]
            if expr.name in self.definitions:
                return self.number(self.definitions[expr.name], point)
            raise Unchecked(f"{expr.name} has no value")
        if expr.is_Rational:
            return mp.mpf(int(expr.p)) / int(expr.q)
        if expr is sp.pi:
            return +mp.pi
        if expr is sp.E:
            return +mp.e
        if expr is sp.oo:
            return mp.inf
        if expr is -sp.oo:
            return -mp.inf
        if expr is sp.zoo or expr is sp.nan or expr is sp.I:
            raise Undefined("no real value")
        if expr.is_Add:
            return mp.fsum(self.number(a, point) for a in expr.args)
        if expr.is_Mul:
            result = mp.mpf(1)
            for factor in expr.args:
                result *= self.number(factor, point)
            return result
        if expr.is_Pow or _is(expr, sp.exp):
            if _is(expr, sp.exp):
                return self._power(+mp.e, self.number(expr.args[0], point), None)
            base, exponent = expr.args
            return self._power(self.number(base, point), self.number(exponent, point), exponent)
        if isinstance(expr, sp.Integral):
            return self._integral(expr, point)
        if _is(expr, DERIV):
            body, variable, order = expr.args
            return self.derivative(body, variable.name, point, int(order))
        if _is(expr, PRIMED):
            symbol, order = expr.args
            body = self.definitions.get(symbol.name)
            names = free(body) - set(self.definitions) if body is not None else set()
            if len(names) != 1:
                raise Unchecked(f"{symbol.name}' is not defined")
            return self.derivative(body, names.pop(), point, int(order))
        if _is(expr, APPLY):
            name, argument, order = expr.args
            if name.name not in self.functions:
                raise Unchecked(f"{name.name} is not defined")
            variable, body = self.functions[name.name]
            at = self.number(argument, point)
            if order == 0:
                return self.number(body, {**point, variable: at})
            return self.derivative(body, variable, {**point, variable: at}, int(order))
        if _is(expr, BETWEEN):
            body, variable, start, stop = expr.args
            ends = [self.number(v, point) for v in (stop, start)]
            if any(mp.isinf(v) for v in ends):
                raise Unchecked("evaluation at infinity")
            high, low = (self.number(body, {**point, variable.name: v}) for v in ends)
            return high - low
        if _is(expr, TOTAL) or _is(expr, PRODUCT):
            return self._series(expr, point)
        if _is(expr, LIMIT):
            return self._limit(expr, point)
        return self._function(expr, point)

    def _power(self, base, exponent, written):
        if base == 0:
            if exponent <= 0:
                raise Undefined("zero to a power that is not positive")
            return mp.mpf(0)
        if not mp.isinf(base) and not mp.isinf(exponent) and abs(exponent * mp.log(abs(base))) > 10**6:
            raise Undefined("number too large")
        if base < 0 and exponent != int(exponent):
            # Odd roots of negative numbers are real.
            if written is not None and written.is_number:
                for root in (3, 5, 7):
                    times = exponent * root
                    if abs(times - mp.nint(times)) < mp.mpf(10) ** -12:
                        return (-1) ** int(mp.nint(times)) * mp.power(-base, exponent)
            raise Undefined("root of a negative number")
        return mp.power(base, exponent)

    def _function(self, expr, point):
        if len(expr.args) != 1 and not (_is(expr, sp.log) and len(expr.args) == 2):
            raise Unchecked("unsupported function")
        x = self.number(expr.args[0], point)
        if _is(expr, sp.Abs):
            return abs(x)
        if _is(expr, sp.log) or _is(expr, LOG):
            if x <= 0:
                raise Undefined("logarithm of a number that is not positive")
            if _is(expr, LOG) and self.log_base:
                return mp.log(x, self.log_base)
            return mp.log(x)
        if _is(expr, FACTORIAL):
            if x < 0 or x != int(x) or x > 200:
                raise Undefined("factorial")
            return mp.factorial(x)
        turn = mp.pi / 180 if self.degrees else 1
        forward = {
            sp.sin: mp.sin, sp.cos: mp.cos, sp.tan: mp.tan, sp.sec: mp.sec, sp.csc: mp.csc, sp.cot: mp.cot,
        }
        if expr.func in forward:
            if abs(x) > 10**30:
                raise Undefined("angle too large")
            return forward[expr.func](x * turn)
        inverse = {sp.asin: mp.asin, sp.acos: mp.acos, sp.atan: mp.atan}
        if expr.func in inverse:
            return inverse[expr.func](x) / turn
        other = {
            sp.sinh: mp.sinh, sp.cosh: mp.cosh, sp.tanh: mp.tanh,
            sp.asinh: mp.asinh, sp.acosh: mp.acosh, sp.atanh: mp.atanh,
        }
        if expr.func in other:
            if abs(x) > 10**6:
                raise Undefined("number too large")
            return other[expr.func](x)
        raise Unchecked(f"unsupported function {expr.func}")

    def _integral(self, expr, point):
        if len(expr.limits) != 1 or is_antiderivative(expr):
            raise Unchecked("indefinite integral has no value")
        variable, start, stop = expr.limits[0]
        a, b = self.number(start, point), self.number(stop, point)
        if a == b:
            return mp.mpf(0)
        if mp.isinf(a) and mp.isinf(b):
            middle = mp.mpf(0)
        elif mp.isinf(b):
            middle = a + 1
        elif mp.isinf(a):
            middle = b - 1
        else:
            middle = a + (b - a) * mp.mpf("0.4371")

        def integrand(t):
            return self.number(expr.function, {**point, variable.name: t})

        with mp.workdps(20):
            whole, error = mp.quad(integrand, [a, b], error=True)
            split = mp.quad(integrand, [a, middle, b])
        # Two subdivisions must agree, or the integral may be singular or divergent.
        if error > mp.mpf("1e-8") * max(1, abs(whole)) or abs(whole - split) > mp.mpf("1e-8") * max(1, abs(whole)):
            raise Undefined("integral did not converge")
        return split

    def _series(self, expr, point):
        body, variable, start, stop = expr.args
        first, last = self.number(start, point), self.number(stop, point)
        adding = _is(expr, TOTAL)
        if mp.isinf(first) or first != int(first) or (not mp.isinf(last) and last != int(last)):
            raise Undefined("sum limits are not whole numbers")

        def term(k):
            return self.number(body, {**point, variable.name: mp.mpf(k)})

        result = mp.mpf(0 if adding else 1)
        if mp.isinf(last):
            if not adding or last < 0:
                raise Unchecked("infinite product")
            small = 0
            for k in range(int(first), int(first) + 1500):
                value = term(k)
                result += value
                small = small + 1 if abs(value) < mp.mpf("1e-16") * max(1, abs(result)) else 0
                if small >= 5:
                    return result
            raise Undefined("series converges too slowly to check")
        if last - first > 2000:
            raise Unchecked("too many terms")
        for k in range(int(first), int(last) + 1):
            result = result + term(k) if adding else result * term(k)
        return result

    def _limit(self, expr, point):
        body, variable, target, side = expr.args
        at = self.number(target, point)
        with mp.workdps(90):
            values = []
            for sign in [int(side)] if side != 0 else [1, -1]:
                for k in (12, 16, 20):
                    step = mp.mpf(10) ** -k
                    if mp.isinf(at):
                        x = mp.sign(at) / step
                    else:
                        x = at + sign * step
                    values.append(self.number(body, {**point, variable.name: x}))
                if mp.isinf(at):
                    break
            last = values[-1]
            if any(abs(v - last) > mp.mpf("1e-5") * max(1, abs(last)) for v in values):
                raise Undefined("limit does not settle")
        return last

    # Derivatives.

    def has_antiderivative(self, expr, seen=()) -> bool:
        for node in nodes(expr):
            if is_antiderivative(node):
                return True
            if isinstance(node, sp.Symbol) and node.name in self.definitions and node.name not in seen:
                if self.has_antiderivative(self.definitions[node.name], (*seen, node.name)):
                    return True
        return False

    def derivative(self, expr, variable: str, point: dict, order: int = 1):
        """d/d(variable) at ``point``, which must give the variable a value.

        An indefinite integral differentiates to its integrand, so any constant
        of integration drops out.
        """
        if time.monotonic() > self.deadline:
            raise Unchecked("took too long")
        if variable not in point:
            raise Unchecked(f"no point to differentiate at for {variable}")
        if isinstance(expr, sp.MatrixBase):
            return [self.derivative(v, variable, point, order) for v in expr]
        # The definition of the variable itself must not be used while it varies.
        if not self.has_antiderivative(expr) and not any(isinstance(n, sp.Integral) for n in nodes(expr)):

            def at(t):
                return self.number(expr, {**point, variable: t})

            return mp.diff(at, point[variable], order)
        if order != 1:
            raise Unchecked("higher derivative of an integral")
        if isinstance(expr, sp.Symbol):
            return self.derivative(self.definitions[expr.name], variable, point)
        if expr.is_Add:
            return mp.fsum(self.derivative(a, variable, point) for a in expr.args)
        if expr.is_Mul:
            total = mp.mpf(0)
            for i, factor in enumerate(expr.args):
                if variable not in self.depends(factor):
                    continue
                part = self.derivative(factor, variable, point)
                for j, other in enumerate(expr.args):
                    if j != i:
                        part *= self.number(other, point)
                total += part
            return total
        if is_antiderivative(expr):
            inner = expr.limits[0][0].name
            if inner == variable:
                return self.number(expr.function, point)
            if inner not in self.definitions:
                raise Unchecked(f"{inner} is not defined in terms of {variable}")
            w = self.number(self.definitions[inner], point)
            rate = self.derivative(self.definitions[inner], variable, point)
            return self.number(expr.function, {**point, inner: w}) * rate
        if isinstance(expr, sp.Integral):
            inner, start, stop = expr.limits[0]
            if variable in free(expr.function) - {inner.name}:
                raise Unchecked("variable inside the integrand")
            total = mp.mpf(0)
            for end, sign in ((stop, 1), (start, -1)):
                if variable in self.depends(end):
                    at = self.number(end, point)
                    value = self.number(expr.function, {**point, inner.name: at})
                    total += sign * value * self.derivative(end, variable, point)
            return total
        raise Unchecked("cannot differentiate a function of an integral")

    def depends(self, expr, seen=()) -> set[str]:
        """Free names, following definitions."""
        names = free(expr)
        for name in list(names):
            if name in self.definitions and name not in seen:
                names |= self.depends(self.definitions[name], (*seen, name))
        return names
