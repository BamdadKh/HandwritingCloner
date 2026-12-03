"""The writer's own symbols: several written variants of each.

Stored as one JSON file, ``{symbol: [variant, ...]}``, where a variant is a
list of strokes and a stroke a list of [x, y] points, y pointing down. Units
are arbitrary but equal in x and y, because layout fits each variant to a box.
"""

import json
from pathlib import Path

import numpy as np

from ..ink.stroke import Stroke


class SymbolLibrary:
    def __init__(self, variants: dict[str, list[list[Stroke]]] | None = None):
        self.variants = variants or {}

    def __contains__(self, symbol: str) -> bool:
        return bool(self.variants.get(symbol))

    def __len__(self) -> int:
        return len(self.variants)

    def add(self, symbol: str, strokes: list[Stroke]) -> None:
        if strokes:
            self.variants.setdefault(symbol, []).append(strokes)

    def merge(self, other: "SymbolLibrary") -> None:
        """Add the variants of another library, leaving out ones already held."""
        for symbol, variants in other.variants.items():
            for strokes in variants:
                if not any(_same(strokes, held) for held in self.variants.get(symbol, [])):
                    self.add(symbol, strokes)

    def pick(self, symbol: str, rng: np.random.Generator) -> list[Stroke] | None:
        """One variant at random, or None if the writer has not written this symbol."""
        options = self.variants.get(symbol)
        if not options:
            return None
        return options[int(rng.integers(len(options)))]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            symbol: [[np.round(s.xy, 2).tolist() for s in variant] for variant in variants]
            for symbol, variants in self.variants.items()
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SymbolLibrary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            {
                symbol: [[Stroke(points) for points in variant] for variant in variants]
                for symbol, variants in data.items()
            }
        )


def _same(a: list[Stroke], b: list[Stroke]) -> bool:
    # Saving rounds to 0.01, so allow for that.
    return len(a) == len(b) and all(
        x.xy.shape == y.xy.shape and np.allclose(x.xy, y.xy, rtol=0, atol=0.02) for x, y in zip(a, b)
    )
