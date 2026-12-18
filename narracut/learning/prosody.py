"""Measure word and phrase endings on the unprocessed source at 10 ms intervals."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, rfft

from narracut import digest
from narracut.learning.features import read_parts
from narracut.review.listen import save
from narracut.studio import activity


def trace(f):
    """Choose the louder channel per frame so phase cancellation cannot erase speech."""
    if f.samplerate != 48000 or f.channels not in (1, 2) or f.frames < 480:
        raise ValueError("Expected mono or stereo 48 kHz speech")
    chunks = []
    for block in f.blocks(480 * 2000, dtype="float32", always_2d=True):
        n = len(block) // 480
        if not n:
            continue
        channels = block[: n * 480].reshape(n, 480, f.channels)
        power = np.mean(channels**2, axis=1)
        loudest = power.argmax(1)
        signal = channels[np.arange(n), :, loudest]
        level = 10 * np.log10(power.max(1) + 1e-12)
        # Decimate by averaging for the periodicity estimate at 8 kHz.
        samples = signal.reshape(n, 80, 6).mean(2)
        chunks.append((level, samples))
    level = np.concatenate([v for v, _ in chunks])
    samples = np.concatenate([v for _, v in chunks]).ravel()
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, 80), 240)[::80]
    rows = []
    for start in range(0, len(windows), 4096):
        x = windows[start : start + 4096]
        x = x - x.mean(1, keepdims=True)
        spectrum = np.abs(rfft(x, n=512)) ** 2
        corr = irfft(spectrum)[:, 20:101]
        corr /= np.sum(x * x, axis=1, keepdims=True) + 1e-8
        periodicity = corr.max(1)
        pitch = np.where(periodicity > 0.35, 8000 / (20 + corr.argmax(1)), 0)
        high = spectrum[:, 96:].sum(1) / (spectrum.sum(1) + 1e-8)
        rows.append(np.column_stack([periodicity, pitch, high]))
    return np.column_stack([level, np.concatenate(rows)]).astype(np.float32)


def measurements(track, parts):
    def region(a, b):
        start = max(0, min(len(track) - 1, round(a / 480)))
        stop = max(start + 1, round(b / 480))
        return track[start:stop]

    def describe(x):
        db, periodicity, pitch, high = x.T
        voiced = pitch[(pitch > 0) & (db > -42)]
        return [
            db.mean(),
            db.max(),
            db.std(),
            (db > -35).mean(),
            periodicity.mean(),
            high.mean(),
            len(voiced) / len(x),
            np.median(voiced) if len(voiced) else 0,
        ]

    rows = []
    for part in parts:
        a, b = part["a"] * 240, part["b"] * 240
        speech = region(a, b)
        phrase = describe(speech)
        tail = describe(speech[-18:])
        words = part["words"] or [(a, b, "")]
        ending = describe(region(*words[-1][:2]))
        for left, right, _ in words:
            word = describe(region(left, right))
            gap = region(left - 2880, left + 2880)[:, 0]
            rows.append(
                [
                    *word,
                    *phrase,
                    *tail,
                    *ending,
                    word[0] - phrase[0],
                    tail[0] - phrase[0],
                    word[7] - ending[7],
                    gap.min(),
                    gap.max() - gap.min(),
                    (gap < -42).mean(),
                    (b - words[-1][1]) / 48000,
                    (words[0][0] - a) / 48000,
                ]
            )
    return np.asarray(rows, dtype=np.float32)


@activity.track("prosody", "source")
def extract(source, utterances, folder, out):
    spec, meta = read_parts(utterances, folder)
    if digest(source) != meta["source"]:
        raise ValueError("Wrong source for prosody")
    with sf.SoundFile(source) as f:
        if f.frames != spec["frames"]:
            raise ValueError("Source length changed")
        data = measurements(trace(f), spec["parts"])
    if not np.isfinite(data).all() or digest(source) != meta["source"]:
        raise ValueError("Invalid or changed audio")
    out.mkdir(parents=True)
    np.save(out / "prosody.npy", data)
    save(
        out / "prosody.json",
        {
            "version": 1,
            "source": meta["source"],
            "utterances": meta["utterances"],
            "data": digest(out / "prosody.npy"),
        },
    )
    print(out, data.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("source", "utterances", "folder", "out"):
        p.add_argument(field, type=Path)
    extract(**vars(p.parse_args()))
