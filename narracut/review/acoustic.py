"""Speech similarity cues independent of any transcript. These are never cuts."""

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks


def similar(x):
    if len(x) < 68:
        return []
    x = x - x.mean(1, keepdims=True)
    x = x - x.mean(0)
    x /= np.maximum(0.001, np.linalg.norm(x, axis=1, keepdims=True))
    scores = np.zeros((min(310, len(x)), len(x)), dtype="f")
    for d in range(34, len(scores)):
        scores[d, :-d] = np.einsum("ij,ij->i", x[d:], x[:-d])
    scores = uniform_filter1d(
        maximum_filter1d(scores, 5, axis=0), 34, axis=1, mode="constant"
    )
    scores[:36] = 0
    score = scores.max(0)
    indices = find_peaks(score, distance=37, height=0.815)[0]
    return [
        (int(i), int(i + scores[:, i].argmax()), round(float(score[i]), 3))
        for i in indices
    ]


def scan_audio(path):
    out = []
    with sf.SoundFile(path) as f:
        w = f.samplerate // 50
        if f.samplerate % 50 or f.samplerate < 16000:
            raise ValueError("Use a sample rate divisible by 50, at least 16 kHz")
        window = np.hanning(w).astype("f")
        for start in range(0, f.frames, 45 * f.samplerate):
            origin = max(0, start - f.samplerate)
            f.seek(origin)
            y = f.read(
                min(f.frames, start + 52 * f.samplerate) - origin,
                dtype="float32",
                always_2d=True,
            )
            y = y[: len(y) // w * w, 0].reshape(-1, w)
            if len(y) < 68:
                continue
            active = uniform_filter1d((np.mean(y * y, axis=1) > 1e-4).astype("f"), 34)
            z = np.abs(rfft(y * window))[:, :160]
            x = np.log(
                0.004
                + np.add.reduceat(
                    z, [2, 4, 6, 9, 13, 18, 24, 32, 42, 55, 72, 94, 122], axis=1
                )
            )
            for i, j, score in similar(x):
                a = origin / f.samplerate + i / 50
                b = origin / f.samplerate + j / 50
                if (
                    start / f.samplerate <= a < start / f.samplerate + 45
                    and min(active[i], active[j]) > 0.28
                ):
                    out.append(
                        {
                            "first_s": round(a, 2),
                            "second_s": round(b, 2),
                            "similarity": score,
                        }
                    )
    return out
