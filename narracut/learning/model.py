"""Small non-causal residual temporal network on frozen speech and word context."""

import mlx.core as mx
import numpy as np
from mlx import nn


class Editor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.audio = nn.Linear(width - 31, 16) if width > 31 else None
        self.input = nn.Linear(47 if self.audio is not None else width, 48)
        self.layers = [
            nn.Conv1d(48, 48, 3, padding=d, dilation=d) for d in [1, 2, 4, 8, 16]
        ]
        self.norms = [nn.LayerNorm(48) for _ in self.layers]
        self.out = nn.Linear(48, 1)
        self.dropout = nn.Dropout(0.22)

    def __call__(self, x):
        if self.audio is not None:
            h = nn.gelu(self.audio(self.dropout(x[..., 31:])))
            x = mx.concatenate([x[..., :31], self.dropout(h)], axis=-1)
        x = self.input(x)
        for layer, norm in zip(self.layers, self.norms):
            x = x + self.dropout(nn.gelu(layer(norm(x))))
        return self.out(x)[..., 0]


def columns(x, audio):
    if audio:
        return x
    return x[:, [*range(19), 21, 22, 23, 27, 28, 29]]


def logits(net, x):
    net.eval()
    return np.array(net(mx.array(x[None]))[0])


def standardize(x, mean, std):
    return np.clip((x - mean) / std, -6, 6).astype(np.float32)
