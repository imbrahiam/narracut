"""Small non-causal residual temporal network on frozen speech and word context.

Inference is plain numpy, so a frozen model runs anywhere (Windows included): `frozen` reads
its safetensors and `logits` runs it. Training uses the same network in mlx (`Editor`),
which needs Apple Silicon; it is imported only when a model is trained.
"""

import json
import struct

import numpy as np
from scipy.special import erf

DILATIONS = [1, 2, 4, 8, 16]


def Editor(width):
    """The trainable network in mlx, with the same weights and names that `frozen` reads."""
    import mlx.core as mx
    from mlx import nn

    class Network(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.audio = nn.Linear(width - 31, 16) if width > 31 else None
            self.input = nn.Linear(47 if self.audio is not None else width, 48)
            self.layers = [
                nn.Conv1d(48, 48, 3, padding=d, dilation=d) for d in DILATIONS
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

    return Network(width)


class Frozen(dict):
    """A trained network's weights as float32 arrays, ready for `logits`."""


def frozen(path):
    """A frozen network's weights from its safetensors file."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        body = f.read()
    weights = Frozen()
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if entry["dtype"] != "F32":
            raise ValueError(f"Unexpected {entry['dtype']} weights in {path}")
        a, b = entry["data_offsets"]
        weights[name] = np.frombuffer(body[a:b], np.float32).reshape(entry["shape"])
    return weights


def gelu(x):
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def linear(w, name, x):
    return x @ w[name + ".weight"].T + w[name + ".bias"]


def layer_norm(w, name, x, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w[name + ".weight"] + w[name + ".bias"]


def conv(w, name, x, dilation):
    """Same-length dilated Conv1d over time; weights as mlx stores them (out, kernel, in)."""
    kernel = w[name + ".weight"]
    pad = np.pad(x, ((dilation, dilation), (0, 0)))
    out = w[name + ".bias"] + sum(
        pad[k * dilation : k * dilation + len(x)] @ kernel[:, k, :].T
        for k in range(kernel.shape[1])
    )
    return out


def forward(w, x):
    x = np.asarray(x, np.float32)
    if "audio.weight" in w:
        x = np.concatenate([x[:, :31], gelu(linear(w, "audio", x[:, 31:]))], axis=-1)
    x = linear(w, "input", x)
    for i, d in enumerate(DILATIONS):
        x = x + gelu(conv(w, f"layers.{i}", layer_norm(w, f"norms.{i}", x), d))
    return linear(w, "out", x)[:, 0]


def columns(x, audio):
    if audio:
        return x
    return x[:, [*range(19), 21, 22, 23, 27, 28, 29]]


def logits(net, x):
    """Scores of one recording (time, features): numpy for frozen weights, mlx while training."""
    if isinstance(net, Frozen):  # an mlx Module is also a dict
        return forward(net, x).astype(np.float32)
    import mlx.core as mx

    net.eval()
    return np.array(net(mx.array(x[None]))[0])


def standardize(x, mean, std):
    return np.clip((x - mean) / std, -6, 6).astype(np.float32)
