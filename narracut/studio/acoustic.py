"""Local spectral comparison. Matches are listening cues, never automatic cuts."""

from math import gcd

import numpy as np
from scipy.signal import resample_poly


def repetition(samples, rate, threshold=0.63):
    # Compare 240 ms of moving spectral envelopes every 20 ms.
    if len(samples) < rate * 0.55:
        return None
    g = gcd(rate, 8000)
    signal = resample_poly(samples[:, 0], 8000 // g, rate // g)
    windows = np.lib.stride_tricks.sliding_window_view(signal, 240)[::160]
    rms = np.mean(windows**2, axis=1)
    voiced = rms > max(1e-6, rms.max() * 0.005)
    power = np.abs(np.fft.rfft(windows * np.hanning(240), n=256)) ** 2
    feats = np.log1p(
        np.add.reduceat(power[:, 2:122], np.arange(0, 120, 6), axis=1) * 100
    )
    feats -= feats.mean(axis=1, keepdims=True)
    feats -= feats.mean(axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(feats, 12, axis=0)
    motion = windows - windows.mean(axis=2, keepdims=True)
    vec = (windows + motion).reshape(len(windows), -1)
    vec /= np.maximum(1e-8, np.linalg.norm(vec, axis=1, keepdims=True))
    active = np.convolve(voiced.astype(int), np.ones(12), "valid") >= 7
    best = threshold
    match = None
    for lag in range(12, min(len(vec), 101)):
        score = np.einsum("ij,ij->i", vec[:-lag], vec[lag:]) * (
            active[:-lag] & active[lag:]
        )
        i = int(score.argmax())
        if score[i] > best:
            best = score[i]
            match = (round(i * 0.02 * rate), round((i + lag) * 0.02 * rate))
    return match


def scan(path, progress, cancelled):
    """Find one strong match per overlapping window, in source frames."""
    import soundfile as sf

    found = []
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        for start in range(0, f.frames, 6 * rate):
            if cancelled():
                return None
            f.seek(start)
            data = f.read(8 * rate, dtype="float32", always_2d=True)
            match = repetition(data, rate, threshold=0.72)
            if match:
                a, b = match
                if not found or start + a - found[-1][0] > rate // 2:
                    found.append(
                        (
                            start + a,
                            start + a,
                            "Similitud acústica",
                            f"Dos sonidos similares separados por {round(1000 * (b - a) / rate)} ms. Revisa ambos antes de cortar.",
                        )
                    )
            progress(round(100 * f.tell() / f.frames))
    return found
