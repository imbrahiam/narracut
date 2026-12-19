"""Recover trustworthy keep and cut labels from a partial, window-aligned human edit.

Only consecutive alignments that one contiguous keep, or one single cut, explains at
waveform level become labels. Every other gap stays unknown: an unexplained gap is
never a confirmed discard.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

from narracut import digest
from narracut.learning.policy import labels
from narracut.review.listen import save

KEEP, CUT = 0, 1
UNKNOWN = -1


def mono(f, start, count, factor):
    """Read `count` samples at the reference rate from a source `factor` times faster."""
    if start < 0:
        return None
    f.seek(start * factor)
    x = f.read(count * factor, dtype="float32", always_2d=True)
    if len(x) < count * factor:
        return None
    y = x.mean(axis=1)
    return resample_poly(y, 1, factor).astype(np.float32) if factor > 1 else y


def correlation(x, y):
    if len(x) != len(y) or len(x) < 2 or x.std() < 1e-6 or y.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def split(reference, before, after):
    """Best single cut point: reference ~ before[:k] ++ after[k:], with one gain."""
    # Level from energy, not from a projection on `before`, which only half matches.
    power = (np.mean(before**2) + np.mean(after**2)) / 2
    gain = float(np.sqrt(np.mean(reference**2) / power)) if power > 1e-12 else 1.0
    gain = gain if 0.2 < gain < 5 else 1.0
    e1 = np.r_[0, np.cumsum((reference - gain * before) ** 2)]
    e2 = np.r_[0, np.cumsum((reference - gain * after) ** 2)]
    cost = e1 + (e2[-1] - e2)
    k = int(np.argmin(cost))
    joined = np.r_[before[:k], after[k:]]
    return k, correlation(reference, joined)


def locate(x, y):
    """Best normalized correlation of `x` inside `y`: (offset, value, runner_up) or None."""
    n = len(x)
    if n < 2 or len(y) < n:
        return None
    x0 = (x - x.mean()).astype(np.float64)
    energy = float(x0 @ x0)
    if energy < 1e-12:
        return None
    y = y.astype(np.float64)
    c = correlate(y, x0, mode="valid", method="fft")
    s1 = np.r_[0, np.cumsum(y)]
    s2 = np.r_[0, np.cumsum(y * y)]
    total, squares = s1[n:] - s1[:-n], s2[n:] - s2[:-n]
    nc = c / np.sqrt(np.maximum(squares - total * total / n, 1e-12) * energy)
    k = int(np.argmax(nc))
    rest = nc.copy()
    rest[max(0, k - n // 2) : k + n // 2 + 1] = -1
    return k, float(nc[k]), float(rest.max()) if len(rest) else -1.0


def explain(ref, raw, r0, s0, r1, s1, w0, w1, factor, threshold, guard):
    """Intervals between two matched windows, or None when no keep or single cut explains them.

    A match is (reference start, source start, length). The reference stretch runs from
    `r0` to the end of the second window. The source can only lose material, so a
    longer source stretch must be explained by one cut.
    """
    dr, ds = r1 - r0, s1 - s0
    span = dr + w1
    reference = mono(ref, r0, span, 1)
    if reference is None:
        return None
    if ds == dr:
        source = mono(raw, s0, span, factor)
        if source is not None and correlation(reference, source) >= threshold:
            return [(s0 + w0, s1, KEEP, "contiguous")]
        return None
    gap = ds - dr
    if gap <= 0:
        return None
    before = mono(raw, s0, span, factor)
    after = mono(raw, s0 + gap, span, factor)
    if before is None or after is None:
        return None
    k, r = split(reference, before, after)
    if r < threshold or k <= guard or k >= span - guard:
        return None
    a, b = s0 + k, s0 + k + gap
    return [
        (s0 + w0, a - guard, KEEP, "contiguous"),
        (a + guard, b - guard, CUT, "single_cut"),
        (b + guard, s1, KEEP, "contiguous"),
    ]


def refine(ref, raw, r0, s0, r1, s1, window, factor, threshold, guard, step, min_std=1e-3, unique=0.9):
    """Explain an unexplained stretch with shorter windows located by waveform correlation.

    Each `step`-sample slice of the reference between the two matches is searched in the
    source stretch. A slice counts only if its correlation reaches `threshold`, no other
    position reaches `unique`, and its offset keeps the mapping monotone with the source
    only losing material. Consecutive slices then go through `explain`, so every recovered
    label still rests on one keep or one cut.
    """
    dr, ds = r1 - r0, s1 - s0
    reference = mono(ref, r0, dr + window, 1)
    source = mono(raw, s0, ds + window, factor)
    if reference is None or source is None:
        return []
    found = []
    positions = list(range(0, len(reference) - step + 1, step))
    if positions and positions[-1] != len(reference) - step:
        positions.append(len(reference) - step)  # cover the far edge
    for p in positions:
        x = reference[p : p + step]
        if x.std() < min_std:
            continue
        hit = locate(x, source)
        if hit is None:
            continue
        q, value, runner = hit
        if value < threshold or runner >= unique or not 0 <= q - p <= ds - dr:
            continue
        found.append((p, q))
    # Longest chain whose source offset (q - p) never decreases.
    best, back = [], []
    for i, (p, q) in enumerate(found):
        prev = [
            j for j in range(i)
            if found[j][0] + step <= p and found[j][1] + step <= q and found[j][1] - found[j][0] <= q - p
        ]
        j = max(prev, key=lambda j: best[j], default=None)
        best.append(1 + (best[j] if j is not None else 0))
        back.append(j)
    if not best:
        return []
    i = int(np.argmax(best))
    chain = []
    while i is not None:
        chain.append(found[i])
        i = back[i]
    chain.reverse()
    out = [(s0 + q, s0 + q + step, KEEP, "refined") for p, q in chain]
    for (p0, q0), (p1, q1) in zip(chain, chain[1:]):
        got = explain(ref, raw, r0 + p0, s0 + q0, r0 + p1, s0 + q1, step, step, factor, threshold, guard)
        if got:
            out += [(a, b, label, "refined_" + kind) for a, b, label, kind in got]
    return out


def recover(matches, ref, raw, window, factor, max_span, threshold=0.95, guard=160, step=0):
    """Return labelled source intervals [(start, end, label, kind)] at the reference rate.

    `guard` samples around every recovered cut edge stay unknown, because fades and
    alignment jitter blur the exact boundary. With `step`, stretches that one keep or one
    cut cannot explain get a second pass with `step`-sample windows.
    """
    rows = sorted((int(r), int(s), float(c)) for r, s, c in matches)
    out = []
    for (r0, s0, _), (r1, s1, _) in zip(rows, rows[1:]):
        out.append((s0, s0 + window, KEEP, "matched"))
        dr = r1 - r0
        if dr < window or dr > max_span:
            continue
        got = explain(ref, raw, r0, s0, r1, s1, window, window, factor, threshold, guard)
        if got is None and step and s1 - s0 > dr:
            got = refine(ref, raw, r0, s0, r1, s1, window, factor, threshold, guard, step)
        out += got or []
    if rows:
        out.append((rows[-1][1], rows[-1][1] + window, KEEP, "matched"))
    return [(a, b, label, kind) for a, b, label, kind in out if b > a]


def resolve(intervals):
    """Merge per label; any overlap between a keep and a cut becomes unknown."""
    events = []
    for a, b, label, _ in intervals:
        events += [(a, 1, label), (b, -1, label)]
    events.sort()
    depth = {KEEP: 0, CUT: 0}
    out, start, prev = [], None, None
    for t, step, label in events:
        if start is not None and t > start and prev is not None:
            out.append((start, t, prev))
        depth[label] += step
        kinds = [k for k, v in depth.items() if v > 0]
        prev = kinds[0] if len(kinds) == 1 else (UNKNOWN if kinds else None)
        start = t
    merged = []
    for a, b, label in out:
        if label is None:
            continue
        if merged and merged[-1][2] == label and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b, label)
        else:
            merged.append((a, b, label))
    return merged


def unit_labels(units, intervals, scale):
    """Central-half labels per ASR unit: 0 keep, 1 cut, -1 unknown or mixed."""
    keep = [(a * scale, b * scale) for a, b, label in intervals if label == KEEP]
    cut = [(a * scale, b * scale) for a, b, label in intervals if label == CUT]
    result = np.full(len(units), UNKNOWN, dtype=np.int64)
    for spans, value in ((keep, KEEP), (cut, CUT)):
        if not spans:
            continue
        # labels() returns 0 when the central half lies inside one of the spans.
        inside = labels(units, spans) == 0
        result[inside & (result == UNKNOWN)] = value
    return result


def build(alignment, reference, source, units_path, out, assisted=None, max_span=5.0, units_rate=None, step=0):
    if out.exists():
        raise FileExistsError(out)
    data = json.loads(alignment.read_text(encoding="utf-8"))
    rate, window = int(data["rate"]), int(data["frames_per_window"])
    with sf.SoundFile(reference) as ref, sf.SoundFile(source) as raw:
        if ref.samplerate != rate or raw.samplerate % rate:
            raise ValueError("Unexpected sample rates")
        factor = raw.samplerate // rate
        intervals = recover(
            data["matches"], ref, raw, window, factor, round(max_span * rate), step=step
        )
    units_rate = units_rate or rate * factor
    if units_rate % rate:
        raise ValueError("Units rate must be a multiple of the alignment rate")
    merged = resolve(intervals)
    with np.load(units_path) as z:
        units = z["units"]
    unit = unit_labels(units, merged, units_rate // rate)
    seconds = {
        name: round(sum(b - a for a, b, l in merged if l == value) / rate, 3)
        for name, value in (("keep", KEEP), ("cut", CUT), ("conflict", UNKNOWN))
    }
    result = {
        "alignment": digest(alignment),
        "reference": digest(reference),
        "units": digest(units_path),
        "rate": rate,
        "source_rate": rate * factor,
        "units_rate": units_rate,
        "refine_step": step,
        "intervals": [[int(a), int(b), int(l)] for a, b, l in merged],
        "seconds": seconds,
        "unit_counts": {
            "keep": int(np.sum(unit == KEEP)),
            "cut": int(np.sum(unit == CUT)),
            "unknown": int(np.sum(unit == UNKNOWN)),
        },
        "kinds": {
            k: sum(1 for *_, kind in intervals if kind == k)
            for k in ("matched", "contiguous", "single_cut", "refined",
                      "refined_contiguous", "refined_single_cut")
        },
        "scope": "Partial human edit of one session. Unexplained gaps stay unknown. Keep this session in one data partition.",
    }
    if assisted is not None:
        plan = json.loads(assisted.read_text(encoding="utf-8"))
        spans = np.asarray(plan["spans"], dtype=np.int64)
        weak = labels(units, spans)
        known = unit >= 0
        result["assisted_agreement"] = {
            "known_units": int(known.sum()),
            "both_keep": int(np.sum(known & (unit == KEEP) & (weak == 0))),
            "both_cut": int(np.sum(known & (unit == CUT) & (weak == 1))),
            "human_keep_assisted_cut": int(np.sum(known & (unit == KEEP) & (weak == 1))),
            "human_cut_assisted_keep": int(np.sum(known & (unit == CUT) & (weak == 0))),
            "assisted_mixed": int(np.sum(known & (weak < 0))),
        }
    np.save(out.with_suffix(".npy"), unit)
    save(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alignment", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("units", type=Path, help="features.npz with ASR units at the source rate")
    p.add_argument("out", type=Path)
    p.add_argument("--assisted", type=Path, help="plan.json of the assisted edit")
    p.add_argument("--max-span", type=float, default=5.0)
    p.add_argument("--units-rate", type=int, help="Sample rate of the unit times (default: source rate)")
    p.add_argument("--refine", type=float, default=0.0,
                   help="Second pass with windows of this many seconds over unexplained stretches")
    a = p.parse_args()
    with sf.SoundFile(a.reference) as f:
        step = round(a.refine * f.samplerate)
    print(json.dumps(build(a.alignment, a.reference, a.source, a.units, a.out, a.assisted,
                           a.max_span, a.units_rate, step)["unit_counts"]))
