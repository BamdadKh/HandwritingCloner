"""Handwriting synthesis network after Graves (2013), arXiv:1308.0850.

Three LSTM layers, a Gaussian attention window over the characters, and a
mixture density output over the next pen offset.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class PenModel(nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 400, window: int = 10, mixtures: int = 20):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, hidden=hidden, window=window, mixtures=mixtures)
        self.vocab_size, self.hidden = vocab_size, hidden
        self.lstm1 = nn.LSTMCell(3 + vocab_size, hidden)
        self.window = nn.Linear(hidden, 3 * window)
        self.lstm2 = nn.LSTM(3 + hidden + vocab_size, hidden, batch_first=True)
        self.lstm3 = nn.LSTM(3 + hidden + vocab_size, hidden, batch_first=True)
        # Per mixture: weight, two means, two deviations, correlation. Plus pen up.
        self.output = nn.Linear(3 * hidden, 6 * mixtures + 1)
        # Start the window narrow and moving slowly, which helps attention form.
        with torch.no_grad():
            self.window.weight *= 0.1
            self.window.bias[window : 2 * window] = 0.0
            self.window.bias[2 * window :] = math.log(0.05)

    def initial_state(self, batch: int, device) -> dict:
        zeros = lambda *shape: torch.zeros(*shape, device=device)
        return {
            "h1": zeros(batch, self.hidden),
            "c1": zeros(batch, self.hidden),
            "w": zeros(batch, self.vocab_size),
            "kappa": zeros(batch, self.window.out_features // 3),
            "phi": None,
            "s2": None,
            "s3": None,
        }

    def forward(self, inputs, text, text_mask, state=None):
        """``inputs`` (B, T, 3), ``text`` one-hot (B, U, V), ``text_mask`` (B, U)."""
        if state is None:
            state = self.initial_state(len(inputs), inputs.device)
        h1, c1, w, kappa = state["h1"], state["c1"], state["w"], state["kappa"]
        positions = torch.arange(text.shape[1], device=inputs.device, dtype=inputs.dtype)
        firsts, windows, phi = [], [], state["phi"]
        for t in range(inputs.shape[1]):
            h1, c1 = self.lstm1(torch.cat([inputs[:, t], w], dim=1), (h1, c1))
            alpha, beta, step = self.window(h1).chunk(3, dim=1)
            kappa = kappa + step.clamp(max=3).exp()
            distance = positions[None, :, None] - kappa[:, None, :]
            # Normalised, unlike the paper, so the window can't start out huge.
            weights = alpha.softmax(dim=1)[:, None, :]
            sharpness = beta.clamp(max=5).exp()[:, None, :]
            phi = (weights * torch.exp(-sharpness * distance**2)).sum(-1) * text_mask
            w = torch.bmm(phi[:, None, :], text)[:, 0]
            firsts.append(h1)
            windows.append(w)
        first = torch.stack(firsts, dim=1)
        attended = torch.stack(windows, dim=1)
        second, s2 = self.lstm2(torch.cat([inputs, first, attended], dim=2), state["s2"])
        third, s3 = self.lstm3(torch.cat([inputs, second, attended], dim=2), state["s3"])
        raw = self.output(torch.cat([first, second, third], dim=2))
        state = {"h1": h1, "c1": c1, "w": w, "kappa": kappa, "phi": phi, "s2": s2, "s3": s3}
        return raw, state


def split_output(raw: torch.Tensor, bias: float = 0.0):
    """Mixture parameters. A higher ``bias`` gives neater, less varied writing."""
    pen_logit = raw[..., 0]
    pi, mu_x, mu_y, log_sx, log_sy, rho = raw[..., 1:].chunk(6, dim=-1)
    log_pi = F.log_softmax(pi * (1 + bias), dim=-1)
    sx = (log_sx - bias).clamp(-7, 5).exp()
    sy = (log_sy - bias).clamp(-7, 5).exp()
    rho = torch.tanh(rho) * 0.95
    return pen_logit, log_pi, mu_x, mu_y, sx, sy, rho


def loss_fn(raw: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean negative log likelihood per real (unpadded) point."""
    pen_logit, log_pi, mu_x, mu_y, sx, sy, rho = split_output(raw)
    dx = (targets[..., 0:1] - mu_x) / sx
    dy = (targets[..., 1:2] - mu_y) / sy
    one_minus = 1 - rho**2
    z = dx**2 + dy**2 - 2 * rho * dx * dy
    log_density = -z / (2 * one_minus) - torch.log(2 * math.pi * sx * sy * one_minus.sqrt())
    offset_nll = -torch.logsumexp(log_pi + log_density, dim=-1)
    pen_nll = F.binary_cross_entropy_with_logits(pen_logit, targets[..., 2], reduction="none")
    return ((offset_nll + pen_nll) * mask).sum() / mask.sum().clamp(min=1)


def draw_point(raw: torch.Tensor, bias: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample (dx, dy, pen_up) for each row of ``raw`` (B, outputs)."""
    pen_logit, log_pi, mu_x, mu_y, sx, sy, rho = split_output(raw, bias)
    device = raw.device
    k = torch.multinomial(log_pi.exp().cpu(), 1, generator=generator).to(device)
    pick = lambda values: values.gather(1, k)[:, 0]
    noise = torch.randn(len(raw), 2, generator=generator).to(device)
    r = pick(rho)
    dx = pick(mu_x) + pick(sx) * noise[:, 0]
    dy = pick(mu_y) + pick(sy) * (r * noise[:, 0] + (1 - r**2).sqrt() * noise[:, 1])
    pen = (torch.rand(len(raw), generator=generator).to(device) < torch.sigmoid(pen_logit)).float()
    return torch.stack([dx, dy, pen], dim=1)
