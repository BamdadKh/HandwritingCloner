"""Strokes for one symbol or word, in em units (see :mod:`.layout`).

A symbol comes from the writer's own samples, else (letters and digits) from
the pen model, else from the built-in shapes below. Every source is fitted to
the box of the built-in shape, which gives the symbol its class: small, tall,
descender, operator, bracket and so on. Flat symbols such as ``−`` or ``→`` are
fitted by width, tiny marks by their longer side, everything else by height.

Built-in shapes are drawn on a grid of tenths of an em: baseline at 0, y down,
small letters up to -4.5, capitals and digits up to -7, descenders to 2.2, and
operators centred on the math axis at -2.5.
"""

import numpy as np

from ..ink.stroke import Stroke, bounds, resample, translate_scale
from .library import SymbolLibrary
from .parse import MathError

SPACING = 0.035  # em between points
WORD_SPACE = 0.3
LETTER_GAP = 0.07


def _line(*points) -> np.ndarray:
    return np.array(points, dtype=np.float64)


def _curve(*points) -> np.ndarray:
    """A smooth (Catmull-Rom) curve through the points."""
    p = np.array(points, dtype=np.float64)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    t = np.linspace(0, 1, 9)[:, None]
    parts = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - 3 * c + d - a) * t**3)
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:])
    ]
    return np.concatenate([parts[0]] + [part[1:] for part in parts[1:]])


def _arc(cx, cy, rx, ry, start=90.0, end=450.0) -> np.ndarray:
    """Part of an ellipse. Degrees, 0 to the right, 90 at the top."""
    a = np.radians(np.linspace(start, end, max(int(abs(end - start) / 12), 6)))
    return np.stack([cx + rx * np.cos(a), cy - ry * np.sin(a)], axis=1)


def _join(*parts) -> np.ndarray:
    return np.concatenate(parts)


def _dot(x, y) -> np.ndarray:
    return _arc(x, y, 0.15, 0.15)


def _mirror(strokes: list) -> list:
    """Flip left to right."""
    right = max(s[:, 0].max() for s in strokes)
    return [np.stack([right - s[:, 0], s[:, 1]], axis=1) for s in strokes]


def _flip(strokes: list, axis=-2.5) -> list:
    """Flip top to bottom about the math axis."""
    return [np.stack([s[:, 0], 2 * axis - s[:, 1]], axis=1) for s in strokes]


def _flat(y, x0=0.0, x1=4.4) -> np.ndarray:
    return _line((x0, y), (x1, y))


def _tilde(y) -> np.ndarray:
    return _curve((0, y + 0.35), (1.1, y - 0.5), (2.2, y), (3.3, y + 0.5), (4.4, y - 0.35))


def _digits() -> dict:
    return {
        "0": [_arc(2, -3.5, 2, 3.5)],
        "1": [_line((0.4, -5.5), (2, -7), (2, 0))],
        "2": [_join(_arc(2, -5, 2, 2, 165, -30), _line((3.7, -4), (0, 0), (4, 0)))],
        "3": [_join(_arc(1.9, -5.25, 1.9, 1.75, 150, -90), _arc(1.9, -1.75, 2.1, 1.75, 90, -150))],
        "4": [_line((3, 0), (3, -7), (0, -2.2), (4.3, -2.2))],
        "5": [_line((3.7, -7), (0.6, -7), (0.4, -3.9)), _arc(1.9, -2.25, 2.1, 2.25, 130, -145)],
        "6": [_join(_curve((3.5, -7), (1.4, -5.4), (0.15, -2.6)), _arc(2.1, -2.2, 2, 2.2, 170, 530))],
        "7": [_line((0, -7), (4, -7), (1.3, 0))],
        "8": [_join(_arc(2, -5.3, 1.7, 1.7, 270, 630), _arc(2, -1.8, 2, 1.8, 90, -270))],
        "9": [_join(_arc(2, -4.8, 2, 2.2, 0, 360), _line((4, -4.8), (3.7, 0)))],
    }


def _bowl() -> np.ndarray:
    return _arc(1.8, -2.25, 1.8, 2.25, 0, 360)


def _arch(x, width) -> np.ndarray:
    w = width
    return _join(
        _curve((x, -2.8), (x + 0.3 * w, -4.2), (x + 0.62 * w, -4.5), (x + 0.92 * w, -3.9), (x + w, -2.7)),
        _line((x + w, -2.7), (x + w, 0)),
    )


def _small_letters() -> dict:
    return {
        "a": [_bowl(), _curve((3.6, -4.5), (3.6, -2), (3.6, -0.5), (4, 0), (4.5, -0.4))],
        "b": [_line((0, -7.2), (0, 0)), _arc(1.8, -2.25, 1.8, 2.25, 180, -180)],
        "c": [_arc(2.1, -2.25, 2.1, 2.25, 45, 315)],
        "d": [_bowl(), _line((3.6, -7.2), (3.6, 0))],
        "e": [_join(_flat(-2.35, 0.1, 3.8), _arc(1.95, -2.25, 1.85, 2.25, 0, 320))],
        "f": [
            _curve((3.4, -6.6), (2.6, -7.2), (1.8, -6.3), (1.6, -3), (1.4, 0), (1, 1.7), (0.3, 2.2), (0, 1.6)),
            _flat(-4.3, 0.2, 3.2),
        ],
        "g": [_bowl(), _curve((3.6, -4.5), (3.6, -2), (3.6, 0), (3.2, 1.7), (1.9, 2.2), (0.5, 1.6))],
        "h": [_line((0, -7.2), (0, 0)), _arch(0, 3.3)],
        "i": [_curve((0.4, -4.5), (0.4, -2), (0.5, -0.5), (0.9, 0), (1.6, -0.5)), _dot(0.4, -6.2)],
        "j": [_curve((2, -4.5), (2, -2), (2, 0), (1.8, 1.7), (0.9, 2.2), (0, 1.7)), _dot(2, -6.2)],
        "k": [_line((0, -7.2), (0, 0)), _line((3.1, -4.5), (0, -2), (3.4, 0))],
        "l": [_curve((0.4, -7.2), (0.4, -3), (0.5, -0.8), (1, 0), (1.8, -0.6))],
        "m": [_line((0, -4.5), (0, 0)), _arch(0, 2.7), _arch(2.7, 2.7)],
        "n": [_line((0, -4.5), (0, 0)), _arch(0, 3.3)],
        "o": [_arc(2, -2.25, 2, 2.25)],
        "p": [_line((0, -4.5), (0, 2.2)), _arc(1.8, -2.25, 1.8, 2.25, 180, -180)],
        "q": [_bowl(), _line((3.6, -4.5), (3.6, 2.2), (4.5, 1.3))],
        "r": [_line((0, -4.5), (0, 0)), _curve((0, -2.8), (0.9, -4.1), (1.9, -4.5), (2.8, -4.1))],
        "s": [_curve((3, -3.9), (1.9, -4.5), (0.5, -3.9), (0.6, -2.9), (1.7, -2.35), (2.9, -1.7), (3, -0.7),
                     (1.8, 0), (0.2, -0.5))],
        "t": [_curve((1.3, -6.2), (1.3, -3), (1.4, -0.8), (1.9, 0), (2.8, -0.5)), _flat(-4.4, 0, 3)],
        "u": [
            _curve((0, -4.5), (0, -2.2), (0.4, -0.4), (1.5, 0), (2.7, -0.8), (3.3, -2)),
            _line((3.3, -4.5), (3.3, 0)),
        ],
        "v": [_line((0, -4.5), (1.7, 0), (3.6, -4.5))],
        "w": [_line((0, -4.5), (1.3, 0), (2.6, -3.4), (3.9, 0), (5.2, -4.5))],
        "x": [
            _curve((0, -3.8), (0.7, -4.5), (1.4, -3.8), (2.4, -0.7), (3.1, 0), (3.8, -0.7)),
            _line((3.7, -4.5), (0.1, 0)),
        ],
        "y": [_line((0.1, -4.5), (1.9, -0.2)), _curve((3.8, -4.5), (2.5, -1.4), (1.3, 1.5), (0.7, 2.2), (0, 2))],
        "z": [_line((0, -4.5), (3.4, -4.5), (0, 0), (3.5, 0))],
    }


def _capitals() -> dict:
    stem = _line((0, -7), (0, 0))
    ring = _arc(3, -3.5, 3, 3.5)
    p_bowl = _join(_flat(-7, 0, 2.2), _arc(2.2, -5.1, 2.1, 1.9, 90, -90), _flat(-3.2, 2.2, 0))
    return {
        "A": [_line((0, 0), (2.5, -7), (5, 0)), _flat(-2.5, 0.9, 4.1)],
        "B": [stem, _join(_flat(-7, 0, 2.2), _arc(2.2, -5.25, 1.8, 1.75, 90, -90), _flat(-3.5, 2.2, 0),
                          _flat(-3.5, 0, 2.4), _arc(2.4, -1.75, 2.1, 1.75, 90, -90), _flat(0, 2.4, 0))],
        "C": [_arc(3, -3.5, 3, 3.5, 45, 315)],
        "D": [stem, _join(_flat(-7, 0, 1.4), _arc(1.4, -3.5, 3.6, 3.5, 90, -90), _flat(0, 1.4, 0))],
        "E": [_line((4, -7), (0, -7), (0, 0), (4, 0)), _flat(-3.6, 0, 3)],
        "F": [_line((4, -7), (0, -7), (0, 0)), _flat(-3.6, 0, 3)],
        "G": [_join(_arc(3, -3.5, 3, 3.5, 45, 340), _line((5.8, -2.3), (5.8, -3.1), (3.4, -3.1)))],
        "H": [stem, _line((4.6, -7), (4.6, 0)), _flat(-3.5, 0, 4.6)],
        "I": [_line((1.5, -7), (1.5, 0)), _flat(-7, 0, 3), _flat(0, 0, 3)],
        "J": [_curve((3.2, -7), (3.2, -4), (3.1, -1.8), (2.5, -0.3), (1.4, 0), (0.3, -0.6), (0, -1.8)),
              _flat(-7, 1.6, 4.6)],
        "K": [stem, _line((4.2, -7), (0, -3), (4.4, 0))],
        "L": [_line((0, -7), (0, 0), (3.8, 0))],
        "M": [_line((0, 0), (0.4, -7), (2.8, -2.4), (5.2, -7), (5.6, 0))],
        "N": [_line((0, 0), (0, -7), (4.6, 0), (4.6, -7))],
        "O": [ring],
        "P": [stem, p_bowl],
        "Q": [ring, _line((3.6, -1.9), (6, 0.4))],
        "R": [stem, p_bowl, _line((1.8, -3.2), (4.5, 0))],
        "S": [_curve((4.1, -6), (2.7, -7), (0.8, -6.5), (0.5, -5.1), (1.6, -4), (3.4, -3.2), (4.3, -1.9),
                     (3.6, -0.5), (2, 0), (0.2, -0.9))],
        "T": [_flat(-7, 0, 5), _line((2.5, -7), (2.5, 0))],
        "U": [_join(_line((0, -7), (0, -2.4)), _arc(2.4, -2.4, 2.4, 2.4, 180, 360), _line((4.8, -2.4), (4.8, -7)))],
        "V": [_line((0, -7), (2.4, 0), (4.8, -7))],
        "W": [_line((0, -7), (1.6, 0), (3.2, -5), (4.8, 0), (6.4, -7))],
        "X": [_line((0, -7), (4.6, 0)), _line((4.6, -7), (0, 0))],
        "Y": [_line((0, -7), (2.4, -3.4), (4.8, -7)), _line((2.4, -3.4), (2.4, 0))],
        "Z": [_line((0, -7), (4.4, -7), (0, 0), (4.6, 0))],
    }


def _greek() -> dict:
    ring = _arc(3, -3.5, 3, 3.5)
    return {
        "α": [_curve((3.9, -4.5), (3, -1.9), (1.8, -0.1), (0.6, -0.4), (0, -2.2), (0.6, -4), (1.7, -4.5),
                     (2.7, -3.2), (3.4, -0.7), (4.2, 0))],
        "β": [_curve((0, 2.2), (0.2, -1), (0.4, -5), (1.2, -7), (2.5, -7), (3.1, -5.8), (2.4, -4.3), (1.2, -3.9),
                     (2.8, -3.5), (3.6, -2), (3, -0.5), (1.6, 0), (0.3, -0.9))],
        "γ": [_curve((0, -3.6), (0.8, -4.5), (1.6, -3.5), (2.3, -0.8), (2.2, 1.4), (1.6, 2.2), (1.3, 1.3),
                     (2, -1), (3.7, -4.5))],
        "δ": [_curve((3, -6.4), (2, -7.2), (0.9, -6.6), (1.3, -5.4), (2.6, -4.3), (3.5, -2.6), (3.1, -0.8),
                     (1.8, 0), (0.5, -0.6), (0.2, -2.2), (1, -3.7), (2.4, -4.2))],
        "ε": [_curve((3.1, -3.9), (1.8, -4.5), (0.5, -3.8), (0.7, -2.7), (2, -2.35)),
              _curve((2, -2.35), (0.6, -1.9), (0.2, -0.8), (1.5, 0), (3.2, -0.6))],
        "ζ": [_curve((0.8, -7), (2.2, -6.7), (3.4, -7), (1.7, -5.2), (0.4, -3), (0.5, -1.1), (1.8, -0.2),
                     (3, 0.4), (2.9, 1.6), (1.8, 2.2))],
        "η": [_curve((0, -3.6), (0.7, -4.5), (1.1, -3.4), (1.1, 0)),
              _curve((1.1, -2.8), (2.2, -4.4), (3.3, -4.2), (3.5, -2.8), (3.5, 0), (3.5, 2.2))],
        "θ": [_arc(2, -3.5, 2, 3.5), _flat(-3.5, 0, 4)],
        "ι": [_curve((0.5, -4.5), (0.5, -2), (0.6, -0.5), (1.1, 0), (1.9, -0.6))],
        "κ": [_line((0, -4.5), (0, 0)), _curve((3.2, -4.5), (1.8, -3.4), (0, -2.2)),
              _curve((0, -2.2), (1.7, -1.8), (2.5, -0.3), (3.4, 0))],
        "λ": [_curve((0.3, -7), (1.3, -6.7), (2.2, -4.5), (3.2, -0.9), (4, 0)), _line((2.2, -4.5), (0, 0))],
        "μ": [_line((0, -4.5), (0, 2.2)), _curve((0, -1.8), (0.5, -0.3), (1.5, 0), (2.6, -0.7), (3.2, -2)),
              _curve((3.2, -4.5), (3.2, -2), (3.3, -0.5), (3.7, 0), (4.3, -0.5))],
        "ν": [_join(_curve((0, -4), (0.7, -4.5), (1.1, -3), (1.6, 0)), _curve((1.6, 0), (3, -2), (3.4, -4.5)))],
        "ξ": [_curve((2.9, -7), (1.4, -6.6), (0.8, -5.4), (1.7, -4.6), (3, -4.7)),
              _curve((3, -4.7), (1.3, -4.1), (0.3, -2.5), (0.8, -0.9), (2.4, -0.2), (3, 0.8), (2.4, 2),
                     (1.5, 2.2))],
        "π": [_curve((0, -3.5), (0.7, -4.4), (2, -4.5), (4.6, -4.5)),
              _curve((1.5, -4.5), (1.3, -1.8), (0.6, 0)),
              _curve((3.3, -4.5), (3.2, -2), (3.4, -0.4), (4, 0), (4.6, -0.6))],
        "ρ": [_curve((0, 2.2), (0.1, -0.5), (0.3, -2.8), (1.1, -4.2), (2.3, -4.5), (3.4, -3.6), (3.5, -1.9),
                     (2.7, -0.4), (1.4, 0), (0.3, -1))],
        "σ": [_join(_flat(-4.5, 4.6, 2), _arc(2, -2.25, 2, 2.25))],
        "τ": [_curve((0, -3.5), (0.7, -4.4), (1.8, -4.5), (3.8, -4.5)),
              _curve((2, -4.5), (1.8, -2), (1.9, -0.5), (2.4, 0), (3.1, -0.4))],
        "υ": [_curve((0, -3.8), (0.7, -4.5), (1.1, -3), (1, -1.4), (1.8, 0), (2.9, -0.5), (3.6, -2.3),
                     (3.2, -4.5))],
        "φ": [_arc(2.4, -2.25, 2.4, 2.25), _line((2.4, -7), (2.4, 2.2))],
        "χ": [_curve((0, -3.8), (0.7, -4.5), (1.4, -3.6), (2.6, 1.2), (3.3, 2.2), (4, 1.6)),
              _line((3.9, -4.5), (0, 2.2))],
        "ψ": [_curve((0, -4.5), (0.2, -2), (1, -0.4), (2.4, 0), (3.8, -0.4), (4.6, -2), (4.8, -4.5)),
              _line((2.4, -6), (2.4, 2.2))],
        "ω": [_curve((0.9, -4.5), (0, -2.4), (0.4, -0.4), (1.5, 0), (2.4, -0.9), (2.6, -2.8)),
              _curve((2.6, -2.8), (2.8, -0.9), (3.7, 0), (4.8, -0.4), (5.2, -2.4), (4.3, -4.5))],
        "Γ": [_line((4, -7), (0, -7), (0, 0))],
        "Δ": [_line((2.5, -7), (5, 0), (0, 0), (2.5, -7))],
        "Θ": [ring, _flat(-3.5, 1.5, 4.5)],
        "Λ": [_line((0, 0), (2.5, -7), (5, 0))],
        "Ξ": [_flat(-7, 0, 4.6), _flat(-3.5, 0.7, 3.9), _flat(0, 0, 4.6)],
        "Π": [_flat(-7, 0, 5), _line((0.7, -7), (0.7, 0)), _line((4.3, -7), (4.3, 0))],
        "Σ": [_line((4.4, -7), (0, -7), (2.6, -3.5), (0, 0), (4.6, 0))],
        "Φ": [_arc(2.7, -3.5, 2.7, 2.3), _line((2.7, -7), (2.7, 0)), _flat(-7, 1.6, 3.8), _flat(0, 1.6, 3.8)],
        "Ψ": [_curve((0, -6.2), (0.3, -3.7), (1.2, -2.4), (2.6, -2), (4, -2.4), (4.9, -3.7), (5.2, -6.2)),
              _line((2.6, -7), (2.6, 0)), _flat(0, 1.5, 3.7)],
        "Ω": [_join(_flat(0, 0, 1.9),
                    _curve((1.9, 0), (0.7, -1.6), (0.3, -3.8), (1.1, -6.1), (3, -7), (4.9, -6.1), (5.7, -3.8),
                           (5.3, -1.6), (4.1, 0)),
                    _flat(0, 4.1, 6))],
    }


def _operators() -> dict:
    less = [_line((4, -4.6), (0, -2.5), (4, -0.4))]
    less_equal = [_line((4, -5.6), (0, -3.6), (4, -1.7)), _flat(-0.2, 0, 4)]
    equals = [_flat(-3.3), _flat(-1.7)]
    plus_minus = [_flat(-3.3, 0, 4.2), _line((2.1, -5.2), (2.1, -1.4)), _flat(0, 0, 4.2)]
    belongs = _join(_flat(-4.6, 4, 2.1), _arc(2.1, -2.5, 2.1, 2.1, 90, 270), _flat(-0.4, 2.1, 4))
    subset = _join(_flat(-4.6, 4.2, 2.1), _arc(2.1, -2.5, 2.1, 2.1, 90, 270), _flat(-0.4, 2.1, 4.2))
    cup = _join(_line((0, -4.8), (0, -2.4)), _arc(2, -2.4, 2, 2.2, 180, 360), _line((4, -2.4), (4, -4.8)))
    head = _line((5.2, -4), (7, -2.5), (5.2, -1))
    double_head = _line((5.4, -4.8), (7.6, -2.5), (5.4, -0.2))
    nabla = [_line((0, -7), (5, -7), (2.5, 0), (0, -7))]
    integral = _curve((4, -8.9), (3.4, -10), (2.5, -9), (2.2, -6), (2, -2.5), (1.8, 1), (1.5, 4), (0.6, 5), (0, 3.9))
    return {
        "+": [_flat(-2.5), _line((2.2, -4.7), (2.2, -0.3))],
        "−": [_flat(-2.5, 0, 4)],
        "×": [_line((0.4, -4.2), (3.8, -0.8)), _line((3.8, -4.2), (0.4, -0.8))],
        "÷": [_flat(-2.5), _dot(2.2, -4.2), _dot(2.2, -0.8)],
        "·": [_dot(0, -2.5)],
        "±": plus_minus,
        "∓": _flip(plus_minus),
        "=": equals,
        "≠": equals + [_line((3.3, -4.9), (1.1, -0.1))],
        "≈": [_tilde(-3.4), _tilde(-1.6)],
        "∼": [_tilde(-2.5)],
        "≡": [_flat(-3.9), _flat(-2.5), _flat(-1.1)],
        "<": less,
        ">": _mirror(less),
        "≤": less_equal,
        "≥": _mirror(less_equal),
        "∝": [_curve((4.8, -4), (3.5, -3.7), (2.3, -2.4), (1.1, -1.1), (0.2, -1.6), (0.2, -3.4), (1.1, -3.9),
                     (2.3, -2.6), (3.5, -1.3), (4.8, -1))],
        "→": [_flat(-2.5, 0, 7), head],
        "↦": [_flat(-2.5, 0, 7), head, _line((0, -4), (0, -1))],
        "⇒": [_flat(-3.3, 0, 6.6), _flat(-1.7, 0, 6.6), double_head],
        "⇔": [_flat(-3.3, 1, 6.6), _flat(-1.7, 1, 6.6), double_head,
              _line((2.2, -4.8), (0, -2.5), (2.2, -0.2))],
        "∞": [_curve((3.5, -2.5), (5, -4), (6.4, -3.8), (7, -2.5), (6.4, -1.2), (5, -1), (3.5, -2.5), (2, -4),
                     (0.6, -3.8), (0, -2.5), (0.6, -1.2), (2, -1), (3.5, -2.5))],
        "∪": [cup],
        "∩": _flip([cup]),
        "∘": [_arc(1, -2.5, 1, 1)],
        "∈": [belongs, _flat(-2.5, 0, 3.7)],
        "∉": [belongs, _flat(-2.5, 0, 3.7), _line((3.4, -5.5), (1, 0.5))],
        "⊂": [subset],
        "⊆": [_join(_flat(-5.4, 4.2, 2), _arc(2, -3.5, 2, 1.9, 90, 270), _flat(-1.6, 2, 4.2)), _flat(0, 0, 4.2)],
        "⊥": [_line((2.3, -5.2), (2.3, 0)), _flat(0, 0, 4.6)],
        "∂": [_curve((0.7, -6.3), (1.8, -7), (3.2, -6), (3.8, -3.7), (3.2, -1), (1.8, 0), (0.5, -0.7), (0.3, -2.4),
                     (1.4, -3.8), (2.8, -3.9), (3.7, -2.9))],
        "∇": nabla,
        "∀": [_line((0, -7), (2.5, 0), (5, -7)), _flat(-4.2, 1, 4)],
        "∃": [_line((0, -7), (4, -7), (4, 0), (0, 0)), _flat(-3.5, 0.6, 4)],
        "∠": [_line((4.4, -4.8), (0, 0), (5.2, 0))],
        "°": [_arc(1, -6, 1, 1)],
        "′": [_line((1, -7.2), (0.2, -4.8))],
        "…": [_dot(0, -0.2), _dot(2.4, -0.2), _dot(4.8, -0.2)],
        "⋯": [_dot(0, -2.5), _dot(2.4, -2.5), _dot(4.8, -2.5)],
        "∅": [_arc(2.4, -2.8, 2.4, 2.8), _line((4.8, -6.2), (0, 0.6))],
        "ħ": [_line((0.6, -7.2), (0.6, 0)), _arch(0.6, 3.1), _line((0, -5.4), (2.4, -6.2))],
        "ℓ": [_curve((0, -1.9), (1.5, -3.4), (2.7, -5.6), (2.4, -7), (1.5, -7), (0.9, -5.6), (0.8, -3),
                     (1, -0.9), (1.8, 0), (3, -0.9))],
        "∫": [integral],
        "∬": [integral, integral + (2.4, 0)],
        "∮": [integral, _arc(2, -2.5, 1.9, 1.9)],
        "∑": [_line((6.4, -6.6), (6, -8), (0, -8), (3.7, -2.5), (0, 3), (6, 3), (6.4, 1.6))],
        "∏": [_flat(-8, 0, 7), _line((1.3, -8), (1.3, 3)), _line((5.7, -8), (5.7, 3))],
        "√": [_line((0, -3), (0.9, -3.5), (2.2, 0), (4, -7), (6.4, -7))],
    }


def _punctuation() -> dict:
    paren = [_curve((1.8, -7.5), (0.6, -5.5), (0, -2.75), (0.6, 0), (1.8, 2))]
    square = [_line((1.6, -7.5), (0, -7.5), (0, 2), (1.6, 2))]
    brace = [_join(_curve((2.4, -7.5), (1.4, -6.9), (1.2, -5.5), (1.1, -3.7), (0, -2.75)),
                   _curve((0, -2.75), (1.1, -1.8), (1.2, 0), (1.4, 1.4), (2.4, 2)))]
    angle = [_line((2, -7.5), (0, -2.75), (2, 2))]
    comma = _curve((0.6, -0.4), (0.7, 0.4), (0, 1.5))
    dollar = _curve((3.6, -5.3), (2.4, -6.2), (0.6, -5.6), (0.7, -4.2), (2, -3.5), (3.4, -2.8), (3.5, -1.4),
                    (2, -0.7), (0.3, -1.5))
    return {
        "(": paren,
        ")": _mirror(paren),
        "[": square,
        "]": _mirror(square),
        "{": brace,
        "}": _mirror(brace),
        "⟨": angle,
        "⟩": _mirror(angle),
        "|": [_line((0, -7.5), (0, 2))],
        "‖": [_line((0, -7.5), (0, 2)), _line((1.5, -7.5), (1.5, 2))],
        ".": [_dot(0, -0.2)],
        ",": [comma],
        ";": [comma, _dot(0.6, -3.4)],
        ":": [_dot(0, -3.6), _dot(0, -0.4)],
        "!": [_line((0, -7), (0, -2)), _dot(0, -0.2)],
        "?": [_curve((0, -5.6), (0.8, -6.9), (2.4, -6.9), (3.1, -5.6), (2.5, -4.4), (1.6, -3.5), (1.5, -2)),
              _dot(1.5, -0.2)],
        "'": [_line((0.6, -7.2), (0.2, -5.2))],
        '"': [_line((0.6, -7.2), (0.2, -5.2)), _line((2, -7.2), (1.6, -5.2))],
        "`": [_line((0, -7.2), (1.1, -5.8))],
        "-": [_flat(-2.5, 0, 2.6)],
        "_": [_flat(0.6, 0, 4)],
        "/": [_line((3.4, -7.3), (0, 1))],
        "\\": [_line((0, -7.3), (3.4, 1))],
        "*": [_line((1.5, -6.8), (1.5, -3.4)), _line((0, -5.95), (3, -4.25)), _line((0, -4.25), (3, -5.95))],
        "^": [_line((0, -5.2), (1.5, -7.2), (3, -5.2))],
        "~": [_tilde(-2.5)],
        "%": [_arc(1.1, -5.6, 1.1, 1.4), _line((4.8, -7), (0.6, 0)), _arc(4.3, -1.4, 1.1, 1.4)],
        "$": [dollar, _line((2, -7.2), (2, 0.3))],
        "#": [_line((1.9, -6.6), (0.9, 0)), _line((4.1, -6.6), (3.1, 0)), _flat(-4.5, 0.3, 5),
              _flat(-2.1, 0, 4.7)],
        "&": [_curve((4.4, 0), (3, -1.6), (1.4, -4), (1, -5.6), (1.7, -6.9), (2.8, -6.7), (2.9, -5.4),
                     (1.8, -4.1), (0.5, -2.9), (0.2, -1.3), (1.3, 0), (2.8, -0.3), (4.2, -2.8))],
        "@": [_arc(3.1, -2.7, 1.2, 1.5),
              _curve((4.3, -4.2), (4.2, -1.8), (5.1, -1.2), (6.1, -2.8), (5.4, -5.4), (3.2, -6.6), (1, -5.5),
                     (0, -3), (0.8, -0.6), (3, 0.4), (5, -0.2))],
    }


# Symbol -> list of (n, 2) arrays in tenths of an em.
BUILTIN: dict[str, list[np.ndarray]] = {
    **_digits(),
    **_small_letters(),
    **_capitals(),
    **_greek(),
    **_operators(),
    **_punctuation(),
}


def _smooth_noise(count: int, amount: float, rng) -> np.ndarray:
    knots = max(count // 8, 3)
    at = np.linspace(0, 1, count)
    return np.stack(
        [np.interp(at, np.linspace(0, 1, knots), rng.normal(0, amount, knots)) for _ in range(2)], axis=1
    )


def jitter_line(points, rng: np.random.Generator, size: float = 1.0) -> Stroke:
    """A slightly uneven stroke along the given points, in em units."""
    stroke = resample(Stroke(points), SPACING * size)
    return Stroke(stroke.xy + _smooth_noise(len(stroke), 0.007 * size, rng))


def _vary(strokes: list[Stroke], rng, amount: float) -> list[Stroke]:
    """Rotate, slant and resize a little about the centre."""
    x0, y0, x1, y1 = bounds(strokes)
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    angle, shear = rng.normal(0, 0.02 * amount), rng.normal(0, 0.03 * amount)
    sx, sy = 1 + np.clip(rng.normal(0, 0.03 * amount, 2), -0.06, 0.06)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, -s], [s, c]]) @ np.array([[sx, -shear], [0, sy]])
    return [Stroke((st.xy - centre) @ matrix.T + centre, st.pressure, st.width, st.speed) for st in strokes]


def _flush_left(strokes: list[Stroke]) -> list[Stroke]:
    return translate_scale(strokes, dx=-bounds(strokes)[0])


def _design_box(symbol: str) -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) of the built-in shape, in em."""
    points = np.concatenate(BUILTIN[symbol]) / 10
    return (*points.min(axis=0), *points.max(axis=0))


def _fit(strokes: list[Stroke], symbol: str) -> list[Stroke]:
    """Scale written strokes into the box of the symbol's class."""
    left, top, right, bottom = _design_box(symbol)
    wide, tall = right - left, bottom - top
    x0, y0, x1, y1 = bounds(strokes)
    w, h = x1 - x0, y1 - y0
    if max(wide, tall) < 0.1:  # dots
        scale = max(wide, tall) / max(w, h, 1e-9) if max(w, h) > 0 else 1.0
    elif wide > 1.6 * tall:
        scale = wide / max(w, h * 1.6, 1e-9)
    else:
        scale = tall / max(h, w / 3, 1e-9)
    dy = (top + bottom) / 2 - (y0 + y1) / 2 * scale
    return translate_scale(strokes, -x0 * scale, dy, scale)


def symbol_strokes(
    symbol: str,
    rng: np.random.Generator,
    library: SymbolLibrary | None = None,
    writer=None,
) -> list[Stroke]:
    """One symbol with its left edge at x = 0 and its baseline at y = 0.

    ``writer`` (a ``render.page.TextWriter``) is only asked for ASCII letters
    and digits. Raises :class:`MathError` for a symbol nothing can draw.
    """
    sample = library.pick(symbol, rng) if library is not None else None
    if sample is None and writer is not None and symbol.isascii() and symbol.isalnum():
        sample = writer(symbol)
    sample = [s for s in sample or [] if len(s)]
    if sample:
        if symbol in BUILTIN:
            sample = _fit(sample, symbol)
        else:  # something only the writer has: treat as a tall character
            _, y0, _, y1 = bounds(sample)
            scale = 0.7 / max(y1 - y0, 1e-9)
            sample = translate_scale(sample, 0, -y1 * scale, scale)
        return _flush_left(_vary([resample(s, SPACING) for s in sample], rng, 0.6))
    if symbol not in BUILTIN:
        raise MathError(f"no glyph for {symbol!r}")
    strokes = [resample(Stroke(points / 10), SPACING) for points in BUILTIN[symbol]]
    strokes = [Stroke(s.xy + _smooth_noise(len(s), 0.006, rng) + rng.normal(0, 0.004, 2)) for s in strokes]
    return _flush_left(_vary(strokes, rng, 1.0))


def word_strokes(
    word: str,
    rng: np.random.Generator,
    library: SymbolLibrary | None = None,
    writer=None,
) -> list[Stroke]:
    """A word or phrase, for ``\\text`` and function names.

    The writer, if given, writes the whole of it. Otherwise it is set symbol by
    symbol. Leading and trailing spaces are the caller's business.
    """
    letters = [c for c in word if not c.isspace()]
    if writer is not None and word.isascii() and any(c.isalnum() for c in word):
        strokes = [s for s in writer(word) if len(s)]
        _, y0, _, y1 = bounds(strokes) if strokes else (0, 0, 0, 0)
        if y1 > y0:  # a flat or empty reply cannot be sized, so set it by hand
            boxes = [_design_box(c) for c in letters]
            top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
            scale = (bottom - top) / (y1 - y0)
            return _flush_left([resample(s, SPACING) for s in translate_scale(strokes, 0, top - y0 * scale, scale)])
    output, x = [], 0.0
    for c in word:
        if c.isspace():
            x += WORD_SPACE
            continue
        strokes = symbol_strokes(c, rng, library)
        output += translate_scale(strokes, dx=x)
        x += bounds(strokes)[2] + LETTER_GAP
    return output
