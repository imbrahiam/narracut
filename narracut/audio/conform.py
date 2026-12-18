"""Recover sample offsets from a previously edited recording of the same takes."""

import itertools

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d


def fingerprints(path):
    # Consecutive samples are strongly correlated. Sample signs across ~24 ms
    # around a reproducible peak. Quantised gains preserve most of these bits.
    taps = np.random.default_rng(27).choice(np.arange(-576, 576), 64, replace=False)
    times, keys = [], []
    with sf.SoundFile(path) as f:
        step = 48000 * 30
        for start in range(0, f.frames, step):
            origin = max(0, start - 576)
            f.seek(origin)
            x = f.read(
                min(f.frames, start + step + 576) - origin,
                dtype="int16",
                always_2d=True,
            )[:, 0].copy()
            i = np.flatnonzero((x == maximum_filter1d(x, 193)) & (x > 64) & (x < 32760))
            i = i[(i >= 576) & (i < len(x) - 576)]
            times.append(i + origin)
            keys.append(
                np.packbits(x[i[:, None] + taps] > 0, axis=1).view("uint64").ravel()
            )
    return np.concatenate(times), np.concatenate(keys)


def matches(raw, clean):
    x, k = fingerprints(raw)
    y, v = fingerprints(clean)
    order = np.argsort(k)
    k = k[order]
    a = np.searchsorted(k, v)
    b = np.searchsorted(k, v, side="right")
    ok = (b - a) == 1
    t = y[ok]
    shifts = x[order[a[ok]]] - t
    # A coincident hash is not evidence of a take. Require multiple peaks
    # with the same sample offset within 200 ms.
    if len(t) < 3:
        return t[:0], shifts[:0]
    order = np.lexsort((t, shifts))
    neighbours = (np.diff(shifts[order]) == 0) & (np.diff(t[order]) <= 9600)
    keep = np.sort(order[np.r_[False, neighbours] & np.r_[neighbours, False]])
    return t[keep], shifts[keep]


def read(f, start, end):
    f.seek(int(start))
    x = f.read(int(end - start), dtype="float32", always_2d=True)
    if len(x) != end - start:
        raise ValueError("Truncated input")
    return x[:, 0]


def boundaries(x, y, t, d, gain):
    indices = np.r_[0, np.flatnonzero(abs(np.diff(d)) > 3) + 1, len(t)]
    offsets = [int(np.median(d[a:b])) for a, b in itertools.pairwise(indices)]
    start = 0
    for j, i in enumerate(indices[1:-1]):
        left, right = t[i - 1], t[i]
        target = read(y, left, right)

        def cost(offset, left=left, right=right, target=target):
            a = read(x, left + offset, right + offset)
            error = np.abs(np.clip(gain * a, -1, 1) - target)
            return np.minimum(error, 0.005)

        # Select the sample that minimises the robust residual across the join.
        change = np.cumsum(cost(offsets[j]) - cost(offsets[j + 1]), dtype=float)
        stop = int(left + np.argmin(np.r_[0, change]))
        yield start, stop, offsets[j]
        start = stop
    yield start, y.frames, offsets[-1]


def residual(x, y, spans, gain):
    for a, b, d in spans:
        for i in range(a, b, 480000):
            end = min(i + 480000, b)
            target = read(y, i, end)
            src = read(x, i + d, end + d)
            delta = np.abs(np.clip(src * gain, -1, 1) - target)
            for u, v in np.flatnonzero(
                np.diff(
                    np.r_[
                        False,
                        maximum_filter1d((delta > 0.002).astype("uint8"), 96) > 0,
                        False,
                    ]
                )
            ).reshape(-1, 2):
                if v - u >= 240:
                    yield (
                        i + int(u),
                        i + int(v),
                        float(delta[u:v].max()),
                        float(np.max(np.abs(target[u:v]))),
                    )


def rebuild(raw, reference, job, gain_db=12):
    """Reconstruct a reference-assisted draft. Never grants review approval."""
    from narracut import digest, write_spans
    from narracut.audio.edit_map import write_timeline
    from narracut.review.listen import save

    with sf.SoundFile(raw) as x, sf.SoundFile(reference) as y:
        if (
            x.samplerate != 48000
            or y.samplerate != 48000
            or x.channels != y.channels
            or x.subtype != "PCM_16"
            or y.subtype != "PCM_16"
        ):
            raise ValueError("Use matching 48 kHz PCM16 sources")
        if job.exists():
            raise FileExistsError(job)
        raw_sha, ref_sha = digest(raw), digest(reference)
        t, d = matches(raw, reference)
        if len(t) < 3 or np.diff(np.r_[0, t, y.frames]).max() > 48000:
            raise ValueError("No reliable reference coverage")
        gain = 10 ** (gain_db / 20)
        ranges = list(boundaries(x, y, t, d, gain))
        spans = [(int(a + offset), int(b + offset)) for a, b, offset in ranges]
        if any(not 0 <= a < b <= x.frames for a, b in spans):
            raise ValueError("Reference exceeds source")
        errors = list(residual(x, y, ranges, gain))
        different = sum(b - a for a, b, *_ in errors)
        if different > y.frames * 0.002 or any(b - a > 4800 for a, b, *_ in errors):
            raise ValueError("Reference mismatch")
        if digest(raw) != raw_sha or digest(reference) != ref_sha:
            raise ValueError("Input changed during alignment")
        job.mkdir(parents=True)
        write_spans(job, x, spans)
        write_timeline(job, spans, x.samplerate)
        report = {
            "status": "reference-assisted draft",
            "source": str(raw.resolve()),
            "sha256": raw_sha,
            "reference": str(reference.resolve()),
            "reference_sha256": ref_sha,
            "edit_sha256": digest(job / "edit.wav"),
            "reference_gain_db": gain_db,
            "frames": y.frames,
            "matches": len(t),
            "spans": len(spans),
            "residual_frames": different,
            "residuals": errors,
        }
        save(job / "conform.json", report)
        print(
            len(t),
            "matches",
            len(spans),
            "spans",
            different,
            "residual frames",
            flush=True,
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("job", type=Path)
    p.add_argument("--gain-db", type=float, default=12)
    rebuild(**vars(p.parse_args()))
