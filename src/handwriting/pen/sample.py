"""Generating handwriting from a trained pen model."""

from pathlib import Path

import numpy as np
import torch

from ..ink.offsets import from_offsets
from ..ink.stroke import Stroke
from .model import draw_point
from .train import encode_text, load_checkpoint


class Writer:
    """Callable that turns a line of text into strokes about 1 unit tall."""

    def __init__(self, checkpoint: str | Path, bias: float = 0.5, seed: int | None = None, device="cpu"):
        self.model, self.charset, self.scale = load_checkpoint(checkpoint, device)
        self.model.eval()
        self.bias, self.device = bias, device
        self.generator = torch.Generator()
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

    @torch.no_grad()
    def __call__(self, text: str, max_points: int | None = None) -> list[Stroke]:
        codes = encode_text(text, self.charset)
        one_hot = torch.zeros(1, len(codes), len(self.charset), device=self.device)
        one_hot[0, torch.arange(len(codes)), torch.tensor(codes)] = 1
        mask = torch.ones(1, len(codes), device=self.device)
        point = torch.zeros(1, 1, 3, device=self.device)
        state, points = None, []
        for _ in range(max_points or 40 * len(codes) + 100):
            raw, state = self.model(point, one_hot, mask, state)
            next_point = draw_point(raw[:, -1], self.bias, self.generator)
            points.append(next_point[0].cpu().numpy())
            point = next_point[:, None]
            # Done once the window has moved onto the trailing space.
            if len(points) > 10 and int(state["phi"][0].argmax()) == len(codes) - 1 and next_point[0, 2] > 0:
                break
        offsets = np.array(points, dtype=np.float64)
        offsets[:, :2] *= self.scale
        offsets[-1, 2] = 1
        return from_offsets(offsets)
