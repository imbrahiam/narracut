"""Find an excerpt inside a mix using speech-band envelopes, independent of filenames."""

import argparse
import subprocess

import numpy as np
from scipy.fft import rfft
from scipy.signal import fftconvolve


def features(path):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "-",
    ]
    parts = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while buf := p.stdout.read(160 * 16000):
            x = np.frombuffer(buf, dtype="<i2")
            x = x[: len(x) // 80 * 80].reshape(-1, 80).astype("f")
            spec = abs(rfft(x * np.hanning(80).astype("f")))[:, 2:36]
            parts.append(np.log(100 + np.add.reduceat(spec, [0, 3, 7, 14, 22], axis=1)))
        if p.wait():
            raise ValueError("Decode failed")
    return np.concatenate(parts)


def locate(ref, query):
    n = len(query)
    if n > len(ref) or n < 100:
        raise ValueError("Invalid query duration")
    query = query - query.mean(0)
    dot = sum(fftconvolve(x, y[::-1], mode="valid") for x, y in zip(ref.T, query.T))

    def rolling(x):
        c = np.vstack([np.zeros(x.shape[1]), x.cumsum(0, dtype="d")])
        return c[n:] - c[:-n]

    energy = (rolling(ref**2) - rolling(ref) ** 2 / n).sum(1)
    scores = dot / np.sqrt(np.maximum(1e-6, energy * (query**2).sum()))
    j = int(scores.argmax())
    return j / 100, float(scores[j])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("narration")
    p.add_argument("mix")
    args = p.parse_args()
    a = features(args.narration)
    b = features(args.mix)
    print("narration_s,mix_s,offset_s,similarity", flush=True)
    for i in sorted({0, 2000, len(a) - 800, *range(30000, len(a) - 800, 30000)}):
        t, s = locate(b, a[i : i + 800])
        print(f"{i / 100:.2f},{t:.2f},{t - i / 100:.2f},{s:.4f}", flush=True)
