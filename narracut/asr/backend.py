"""Which engine runs the Cohere speech model: mlx on Apple Silicon, PyTorch elsewhere.

Both read the same 8-bit mlx-community checkpoint and give the same states and word
times (see cohere_torch), so a recording processed on a Mac and one processed on a
Windows PC with an NVIDIA card feed the same trained models. NARRACUT_ASR_BACKEND=mlx
or =torch forces one.
"""

import os
import platform
import sys
from importlib import metadata

TORCH = "torch"


def chosen():
    forced = os.environ.get("NARRACUT_ASR_BACKEND", "").strip().lower()
    if forced in ("mlx", TORCH):
        return forced
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            metadata.version("mlx-audio")
            return "mlx"
        except metadata.PackageNotFoundError:
            pass
    return TORCH


def name(engine=None):
    """What runs records as their "backend": mlx-audio's version (as before) or the torch port."""
    if (engine or chosen()) == "mlx":
        return metadata.version("mlx-audio")
    return f"{TORCH}-{metadata.version('torch')}+transformers-{metadata.version('transformers')}"


def is_port(backend):
    return str(backend).startswith(TORCH + "-")


def same_encoder(trained, current):
    """Whether states from `current` can feed a model trained on `trained` states.

    Weights, layers and hop must be identical. The torch port reproduces the mlx states
    from the same weights, so it stands in for the mlx-audio version a model was trained on.
    """
    for key, value in trained.items():
        if key == "backend":
            if current.get(key) != value and not is_port(current.get(key)):
                return False
        elif current.get(key) != value:
            return False
    return True


def load_model(path):
    from pathlib import Path

    path = Path(path)
    if not (path / "model.safetensors").is_file():
        raise ValueError("Install local model first")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if chosen() == "mlx":
        import mlx.core as mx
        from mlx_audio.stt import load

        # Bound reusable GPU allocations on machines with shared memory.
        mx.set_cache_limit(256 * 1024**2)
        return load(str(path.resolve()))
    from narracut.asr.cohere_torch import Cohere

    return Cohere(path)


def geometry(net):
    """(hop in 16 kHz samples, subsampling, layers, hidden size) of the loaded model."""
    if hasattr(net, "_frontend"):  # mlx-audio
        return (
            net._frontend.config.hop_length,
            net.config.encoder_config["subsampling_factor"],
            [net.config.word_timestamp_layer, net.config.word_boundary_layer],
            net.config.encoder_config["hidden_size"],
        )
    return net.hop_length, net.subsampling, net.layers, net.hidden_size


def states(net, wave):
    """Undithered encoder states of the timing and boundary layers: ((frames, 2, hidden), frames)."""
    if not hasattr(net, "_frontend"):
        return net.states(wave)
    import mlx.core as mx
    import numpy as np

    net._frontend.config.dither = 0
    dtype = net.model["encoder"].subsampler.layers[0].weight.dtype
    signal = mx.array(wave, dtype=mx.float32)
    x, lengths = net._frontend([net._frontend._normalize_waveform(signal)])
    _, valid, found = net.encode(x.astype(dtype), lengths, timestamps=True)
    limit = int(mx.sum(valid).item())
    layers = geometry(net)[2]
    emb = np.stack([np.array(found[k][0, :limit].astype(mx.float32)) for k in layers], axis=1)
    return emb, limit
