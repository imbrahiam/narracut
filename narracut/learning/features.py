"""Raw-only local repetition and timing features. No edit files enter this step."""

import argparse
import json
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.audio.raw_edit import norm
from narracut.learning.encode import tokens
from narracut.review.listen import save
from narracut.studio import activity


def shifted(values, k):
    out = np.roll(values, k, axis=0)
    if k > 0:
        out[:k] = 0
    elif k < 0:
        out[k:] = 0
    return out


def repetition(ids, starts, states):
    """Compare against nearby earlier and later words, allowing a changed ending."""
    result = []
    for direction in [1, -1]:
        best = np.zeros((len(ids), 6), np.float32)
        for distance in range(1, min(len(ids), 41)):
            k = direction * distance
            dt = np.abs(starts - shifted(starts, k))
            valid = (dt < 18 * 48000) & (shifted(ids, k) > 0)
            same = (ids == shifted(ids, k)) & valid
            nearby = np.zeros(len(ids), np.float32)
            for j in range(-4, 5):
                nearby += shifted(same, j) / (1 + abs(j) * 0.3)
            match = np.where(valid, nearby, 0)
            cosine = np.zeros((len(ids), 2), np.float32)
            x, y = (
                (slice(k, None), slice(None, -k))
                if k > 0
                else (slice(None, k), slice(-k, None))
            )
            cosine[x] = np.einsum("ijk,ijk->ij", states[x], states[y])
            cosine[~valid] = 0
            best[:, :2] = np.maximum(best[:, :2], cosine)
            best[:, 2] = np.maximum(best[:, 2], same / np.sqrt(distance))
            best[:, 3] = np.maximum(best[:, 3], match)
            best[:, 4] = np.maximum(best[:, 4], same * match)
            best[:, 5] = np.maximum(
                best[:, 5], sum(shifted(cosine[:, 0], j) for j in [-1, 0, 1]) / 3
            )
        result.append(best)
    return np.column_stack(result)


def read_parts(utterances, folder):
    meta = json.loads((folder / "encoder.json").read_text(encoding="utf-8"))
    if (
        digest(utterances) != meta["utterances"]
        or digest(folder / "states.npy") != meta["states"]
    ):
        raise ValueError("ASR or embeddings changed")
    spec = json.loads(utterances.read_text(encoding="utf-8"))
    if spec["source_sha256"] != meta["source"] or spec["weights"] != meta["weights"]:
        raise ValueError("Source or encoder mismatch")
    return spec, meta


@activity.track("features", "folder")
def prepare(utterances, folder):
    spec, _meta = read_parts(utterances, folder)
    parts = spec["parts"]
    rows = list(tokens(parts))
    states = np.load(folder / "states.npy").astype(np.float32)
    if states.shape[:2] != (len(rows), 2):
        raise ValueError("Unexpected speech features")
    ids = {}
    basic = []
    units = []
    for i, p in enumerate(parts):
        a, b = p["a"], p["b"]
        before = a - (parts[i - 1]["b"] if i else 0)
        after = (parts[i + 1]["a"] if i + 1 < len(parts) else spec["frames"] // 240) - b
        seq = p["words"] or [[a * 240, b * 240, p["text"]]]
        for j, (left, right, word) in enumerate(seq):
            text = norm(word)
            if text:
                ids.setdefault(text, len(ids) + 1)
            prev = seq[j - 1][1] if j else a * 240
            following = seq[j + 1][0] if j + 1 < len(seq) else b * 240
            last = len(seq) - 1 - j
            units.append([i, j, left, right, ids.get(text, 0)])
            basic.append(
                [
                    j == 0,
                    last == 0,
                    np.log1p(j),
                    np.log1p(last),
                    np.log1p(len(seq)),
                    np.log1p(max(0, right - left) / 480),
                    np.log1p(len(text)),
                    float(bool(text)),
                    np.log1p(max(0, left - prev) / 480),
                    np.log1p(max(0, following - right) / 480),
                    word.endswith(("...", "…", "-")),
                    word.endswith((".", "?", "!")),
                    word.endswith(","),
                    word[:1].isupper(),
                    p["text"].endswith(("...", "…", "-")),
                    np.log1p(before),
                    np.log1p(after),
                    np.log1p(b - a),
                    len(seq) * 200 / (b - a),
                ]
            )
    units = np.array(units, dtype=np.int64)
    features = np.column_stack(
        [basic, repetition(units[:, 4], units[:, 2], states)]
    ).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite features")
    np.savez(folder / "features.npz", units=units[:, :4], x=features)
    save(
        folder / "features.json",
        {
            "encoder": digest(folder / "encoder.json"),
            "data": digest(folder / "features.npz"),
            "version": 1,
        },
    )
    print(folder, features.shape, flush=True)


def load(folder):
    meta = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    encoder = json.loads((folder / "encoder.json").read_text(encoding="utf-8"))
    if (
        meta["version"] != 1
        or digest(folder / "encoder.json") != meta["encoder"]
        or digest(folder / "features.npz") != meta["data"]
        or digest(folder / "states.npy") != encoder["states"]
    ):
        raise ValueError("Stale features")
    with np.load(folder / "features.npz") as f:
        units = f["units"]
        x = f["x"]
    states = np.load(folder / "states.npy").reshape(len(units), -1)
    return encoder, units, np.column_stack([x, states]).astype(np.float32)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("utterances", type=Path)
    p.add_argument("folder", type=Path)
    prepare(**vars(p.parse_args()))
