"""Extract frozen Spanish Conformer states from raw speech, independent of edits."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.literal import audio16, load_model
from narracut.review.listen import save
from narracut.studio import activity


def tokens(parts):
    for i, p in enumerate(parts):
        for a, b, text in p["words"] or [[p["a"] * 240, p["b"] * 240, p["text"]]]:
            yield i, int(a), int(b), text


@activity.track("encode")
def extract(source, utterances, model, out, *, second_pass=False):
    import mlx.core as mx

    spec = json.loads(utterances.read_text())
    sha = digest(source)
    activity.identify(source, sha)
    weights = digest(model / "model.safetensors")
    if sha != spec["source_sha256"] or (not second_pass and weights != spec["weights"]):
        raise ValueError("Recording or model mismatch")
    if second_pass and weights == spec["weights"]:
        raise ValueError("Second pass needs different encoder weights")
    out.mkdir(parents=True)
    net = load_model(model)
    net._frontend.config.dither = 0
    hop = (
        net._frontend.config.hop_length
        * net.config.encoder_config["subsampling_factor"]
        * 3
    )
    dtype = net.model["encoder"].subsampler.layers[0].weight.dtype
    layers = [net.config.word_timestamp_layer, net.config.word_boundary_layer]
    rows = list(tokens(spec["parts"]))
    intervals = np.array([(a, b) for i, a, b, w in rows])
    centers = intervals.mean(axis=1)
    if (
        np.any(intervals[:, 0] < 0)
        or np.any(intervals[:, 1] > spec["frames"])
        or np.any(intervals[:, 0] > intervals[:, 1])
    ):
        raise ValueError("Invalid ASR time")
    features = np.zeros(
        (len(rows), len(layers), net.config.encoder_config["hidden_size"]), np.float16
    )
    with sf.SoundFile(source) as f:
        if f.samplerate != 48000 or f.frames != spec["frames"]:
            raise ValueError("Expected matching 48 kHz source")
        block = 24 * f.samplerate
        for start in range(0, f.frames, block):
            activity.progress(start, f.frames)
            idx = np.flatnonzero((centers >= start) & (centers < start + block))
            if not len(idx):
                continue
            a = max(0, start - 3 * f.samplerate)
            b = min(f.frames, start + block + 3 * f.samplerate)
            signal = mx.array(audio16(f, a, b), dtype=mx.float32)
            x, lengths = net._frontend([net._frontend._normalize_waveform(signal)])
            _, valid, states = net.encode(x.astype(dtype), lengths, timestamps=True)
            limit = int(mx.sum(valid).item())
            emb = np.stack(
                [np.array(states[k][0, :limit].astype(mx.float32)) for k in layers],
                axis=1,
            )
            for j in idx:
                left, right = np.rint((intervals[j] - a) / hop).astype(int)
                left = max(0, min(left, limit - 1))
                v = emb[left : max(left + 1, right)].mean(0)
                features[j] = v / np.maximum(
                    np.linalg.norm(v, axis=1, keepdims=True), 1e-8
                )
            if start % (block * 100) == 0:
                print(start // block, len(rows), limit, flush=True)
    if (
        not np.isfinite(features).all()
        or np.any(np.linalg.norm(features, axis=-1) < 0.9)
        or digest(source) != sha
    ):
        raise ValueError("Incomplete embeddings or changed recording")
    np.save(out / "states.npy", features)
    save(
        out / "encoder.json",
        {
            "source": sha,
            "utterances": digest(utterances),
            "weights": weights,
            "layers": layers,
            "hop": hop,
            "states": digest(out / "states.npy"),
            "backend": version("mlx-audio"),
            **({"alignment_weights": spec["weights"]} if second_pass else {}),
        },
    )
    print(out, features.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "utterances", "model", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--second-pass", action="store_true")
    extract(**vars(parser.parse_args()))
