"""A parser for the subset of LaTeX that handwritten solutions use.

The result is a small tree that both the layout and the answer checker read.
Anything outside the subset raises :class:`MathError` rather than being
guessed at.
"""

import re
from dataclasses import dataclass, field


class MathError(ValueError):
    """The LaTeX uses something this parser does not handle."""


@dataclass
class Sym:
    """One symbol or function name.

    ``kind`` is ``ord``, ``op`` (binary operator), ``rel``, ``punct``,
    ``open``, ``close``, ``func`` (a name such as sin) or ``big`` (an integral,
    sum or product).
    """

    text: str
    kind: str = "ord"


@dataclass
class Row:
    items: list = field(default_factory=list)


@dataclass
class Scripts:
    base: object
    sup: object = None
    sub: object = None


@dataclass
class Frac:
    num: object
    den: object


@dataclass
class Sqrt:
    body: object
    index: object = None


@dataclass
class Delim:
    """``\\left( ... \\right)``: brackets stretched to fit. Empty text means none."""

    left: str
    body: object
    right: str


@dataclass
class Matrix:
    rows: list  # list of rows, each a list of Row cells
    left: str = ""
    right: str = ""
    align_left: bool = False


@dataclass
class Text:
    text: str


@dataclass
class Space:
    width: float


@dataclass
class Accent:
    body: object
    kind: str  # "vec", "bar" or "hat"


GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

COMMANDS = {
    "cdot": ("·", "op"), "times": ("×", "op"), "div": ("÷", "op"), "pm": ("±", "op"), "mp": ("∓", "op"),
    "cup": ("∪", "op"), "cap": ("∩", "op"), "circ": ("∘", "op"),
    "le": ("≤", "rel"), "leq": ("≤", "rel"), "ge": ("≥", "rel"), "geq": ("≥", "rel"),
    "ne": ("≠", "rel"), "neq": ("≠", "rel"), "approx": ("≈", "rel"), "equiv": ("≡", "rel"),
    "sim": ("∼", "rel"), "propto": ("∝", "rel"), "to": ("→", "rel"), "rightarrow": ("→", "rel"),
    "Rightarrow": ("⇒", "rel"), "implies": ("⇒", "rel"), "iff": ("⇔", "rel"), "Leftrightarrow": ("⇔", "rel"),
    "in": ("∈", "rel"), "notin": ("∉", "rel"), "subset": ("⊂", "rel"), "subseteq": ("⊆", "rel"),
    "perp": ("⊥", "rel"), "mapsto": ("↦", "rel"),
    "infty": ("∞", "ord"), "partial": ("∂", "ord"), "nabla": ("∇", "ord"), "forall": ("∀", "ord"),
    "exists": ("∃", "ord"), "angle": ("∠", "ord"), "degree": ("°", "ord"), "prime": ("′", "ord"),
    "ldots": ("…", "ord"), "dots": ("…", "ord"), "cdots": ("⋯", "ord"), "emptyset": ("∅", "ord"),
    "hbar": ("ħ", "ord"), "ell": ("ℓ", "ord"),
    "int": ("∫", "big"), "iint": ("∬", "big"), "oint": ("∮", "big"), "sum": ("∑", "big"), "prod": ("∏", "big"),
    "langle": ("⟨", "open"), "rangle": ("⟩", "close"), "lvert": ("|", "open"), "rvert": ("|", "close"),
    "lbrace": ("{", "open"), "rbrace": ("}", "close"), "{": ("{", "open"), "}": ("}", "close"),
    "|": ("‖", "ord"), "%": ("%", "ord"), "$": ("$", "ord"), "#": ("#", "ord"),
}

FUNCTIONS = {
    "sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "ln", "log", "exp", "lim", "max", "min", "det", "gcd", "deg", "dim", "ker", "sup", "inf", "arg",
}

SPACES = {",": 0.17, ":": 0.22, ";": 0.28, "!": -0.17, " ": 0.25, "quad": 1.0, "qquad": 2.0}

# Font commands that change nothing in handwriting.
STYLE = {"mathrm", "mathit", "mathbf", "mathbb", "mathcal", "boldsymbol", "bm", "displaystyle", "textstyle", "limits"}

ACCENTS = {"vec": "vec", "overrightarrow": "vec", "bar": "bar", "overline": "bar", "hat": "hat", "widehat": "hat"}

ENVIRONMENTS = {
    "matrix": ("", ""), "pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"),
    "Bmatrix": ("{", "}"), "cases": ("{", ""), "aligned": ("", ""),
}

CHARACTERS = {
    "+": ("+", "op"), "-": ("−", "op"), "*": ("·", "op"), "=": ("=", "rel"), "<": ("<", "rel"),
    ">": (">", "rel"), "(": ("(", "open"), "[": ("[", "open"), ")": (")", "close"), "]": ("]", "close"),
    ",": (",", "punct"), ";": (";", "punct"), ":": (":", "rel"), "|": ("|", "ord"), "'": ("′", "ord"),
}

# Deeper nesting than this is not something anyone writes by hand.
MAX_DEPTH = 40

DELIMITERS = {"(", ")", "[", "]", "|", ".", "\\{", "\\}", "\\langle", "\\rangle", "\\|", "\\lvert", "\\rvert"}


def tokenize(source: str) -> list[tuple[str, int]]:
    """Tokens with the position each starts at. Whitespace is skipped."""
    tokens, i = [], 0
    while i < len(source):
        c = source[i]
        if c == "\\":
            j = i + 1
            while j < len(source) and source[j].isalpha():
                j += 1
            if j == i + 1:
                j = min(i + 2, len(source))
            tokens.append((source[i:j], i))
            i = j
        elif c.isspace():
            i += 1
        else:
            tokens.append((c, i))
            i += 1
    return tokens


class _Parser:
    def __init__(self, source: str):
        self.source = source
        self.tokens = tokenize(source)
        self.pos = 0
        self.depth = 0

    def peek(self):
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise MathError(f"unexpected end of {self.source!r}")
        self.pos += 1
        return token

    def expect(self, token):
        if self.take() != token:
            raise MathError(f"expected {token!r} in {self.source!r}")

    def row(self, stops=()) -> Row:
        items = []
        while (token := self.peek()) is not None and token not in stops:
            if token in ("^", "_"):
                self.take()
                base = items.pop() if items else Sym("", "ord")
                if not isinstance(base, Scripts):
                    base = Scripts(base)
                slot = "sup" if token == "^" else "sub"
                if getattr(base, slot) is not None:
                    raise MathError(f"double {token} in {self.source!r}")
                setattr(base, slot, self.argument())
                items.append(base)
            else:
                items.append(self.atom())
        return Row(items)

    def argument(self):
        """A braced group or a single token, as used after ^, _ and commands."""
        if self.peek() == "{":
            self.take()
            body = self.row(stops=("}",))
            self.expect("}")
            return body
        return self.atom()

    def raw_group(self) -> str:
        """The literal text of a braced group, for text commands and environment names.

        Read from the source rather than the tokens, so spaces survive.
        """
        self.expect("{")
        start = self.tokens[self.pos - 1][1] + 1
        depth = 1
        while True:
            token = self.take()
            depth += token == "{"
            depth -= token == "}"
            if depth == 0:
                end = self.tokens[self.pos - 1][1]
                return self.source[start:end]

    def text_group(self) -> str:
        """The words of a text command. Math or commands inside are not supported."""
        text = re.sub(r"\\[,;: ]|(?<!\\)~", " ", self.raw_group())
        if re.search(r"(?<!\\)\$|\\(?![{}%$#&_])", text):
            raise MathError(f"only plain words may go in \\text: {text!r}")
        # Unescaped braces only group; escaped ones are written.
        return re.sub(r"\\(.)", r"\1", re.sub(r"(?<!\\)[{}]", "", text))

    def skip_row_gap(self):
        """The optional ``*`` and ``[4pt]`` after ``\\``."""
        if self.peek() == "*":
            self.take()
        if self.peek() == "[":
            start = self.tokens[self.pos][1]
            found = re.match(r"\[\s*-?[\d.]+\s*(pt|em|ex|mm|cm)\s*\]", self.source[start:])
            while found and self.pos < len(self.tokens) and self.tokens[self.pos][1] < start + found.end():
                self.take()

    def delimiter(self) -> str:
        token = self.take()
        if token not in DELIMITERS:
            raise MathError(f"{token!r} is not a delimiter")
        return {".": "", "\\{": "{", "\\}": "}", "\\langle": "⟨", "\\rangle": "⟩", "\\|": "‖",
                "\\lvert": "|", "\\rvert": "|"}.get(token, token)

    def atom(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise MathError(f"nested too deeply: {self.source[:60]!r}")
        node = self._atom()
        self.depth -= 1
        return node

    def _atom(self):
        token = self.take()
        if token == "{":
            body = self.row(stops=("}",))
            self.expect("}")
            return body
        if token == "}":
            raise MathError(f"unbalanced braces in {self.source!r}")
        if not token.startswith("\\"):
            if token in CHARACTERS:
                return Sym(*CHARACTERS[token])
            if token == "&":
                raise MathError(f"& outside a matrix in {self.source!r}")
            return Sym(token)
        name = token[1:]
        if name in GREEK:
            return Sym(GREEK[name])
        if name in COMMANDS:
            return Sym(*COMMANDS[name])
        if name in FUNCTIONS:
            return Sym(name, "func")
        if name in SPACES:
            return Space(SPACES[name])
        if name in STYLE:
            return Row([]) if name in {"displaystyle", "textstyle", "limits"} else self.argument()
        if name in ACCENTS:
            return Accent(self.argument(), ACCENTS[name])
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            return Frac(self.argument(), self.argument())
        if name == "binom":
            return Delim("(", Matrix([[self.argument()], [self.argument()]]), ")")
        if name == "sqrt":
            index = None
            if self.peek() == "[":
                self.take()
                index = self.row(stops=("]",))
                self.expect("]")
            return Sqrt(self.argument(), index)
        if name in ("text", "textrm", "operatorname", "textit", "mbox"):
            return Text(self.text_group())
        if name == "left":
            left = self.delimiter()
            body = self.row(stops=("\\right",))
            self.expect("\\right")
            return Delim(left, body, self.delimiter())
        if name == "right":
            raise MathError(f"\\right without \\left in {self.source!r}")
        if name == "begin":
            return self.environment(self.raw_group())
        if name in ("big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr"):
            return Sym(self.delimiter(), "ord")
        raise MathError(f"unsupported command \\{name}")

    def environment(self, name: str):
        if name not in ENVIRONMENTS:
            raise MathError(f"unsupported environment {name!r}")
        rows, cells = [], []
        while True:
            cells.append(self.row(stops=("&", "\\\\", "\\end")))
            token = self.take()
            if token == "\\\\":
                self.skip_row_gap()
            if token == "\\\\" or token == "\\end":
                if any(c.items for c in cells) or token == "\\\\":
                    rows.append(cells)
                cells = []
                if token == "\\end":
                    if self.raw_group() != name:
                        raise MathError(f"\\begin{{{name}}} closed by a different \\end")
                    break
        rows = [r for r in rows if any(c.items for c in r)]
        left, right = ENVIRONMENTS[name]
        return Matrix(rows, left, right, align_left=name in ("cases", "aligned"))


def parse(source: str) -> Row:
    """Parse LaTeX math (no surrounding $) into a :class:`Row`."""
    source = source.strip()
    if source.startswith("$") and source.endswith("$"):
        source = source.strip("$")
    parser = _Parser(source)
    tree = parser.row()
    if parser.peek() is not None:
        raise MathError(f"unexpected {parser.peek()!r} in {source!r}")
    return tree
