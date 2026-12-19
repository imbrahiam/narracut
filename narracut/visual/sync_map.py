"""Estimate piecewise offsets around sparse, manually checked anchors."""

import argparse
import csv

import numpy as np

from narracut.visual.match_video import features, locate


def track(a, b, anchors):
    offsets = []
    for i in range(0, len(a) - 100, 100):
        t = i / 100
        pred = np.interp(t, anchors[:, 0], anchors[:, 1])
        lo = max(0, round(100 * (pred - 7)))
        hi = min(len(b), round(100 * (pred + 8)))
        if hi - lo < 100:
            continue
        pos, score = locate(b[lo:hi], a[i : i + 100])
        off = round(pos + (lo - i) / 100, 2)
        offsets.append((int(t), off, score))
    return offsets


def runs(rows):
    result = []
    for t, off, score in rows:
        if score < 0.65:
            continue
        if result and abs(result[-1][2] - off) < 0.025 and t - result[-1][1] <= 3:
            result[-1][1] = t + 1
            result[-1][3] += 1
        else:
            result.append([t, t + 1, off, 1])
    return [r for r in result if r[3] >= 3]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["narration", "mix", "anchors", "out"]:
        p.add_argument(key)
    args = p.parse_args()
    anchors = np.loadtxt(args.anchors, delimiter=",", skiprows=1, ndmin=2)
    if np.any(np.diff(anchors[:, 0]) <= 0):
        raise ValueError("Unordered anchors")
    rows = track(features(args.narration), features(args.mix), anchors)
    with open(args.out, "w", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mp3_start_s",
                "mp3_end_s",
                "offset_s",
                "support_s",
                "mix_start_s",
                "mix_end_s",
            ]
        )
        for a, b, o, n in runs(rows):
            w.writerow([a, b, o, n, round(a + o, 2), round(b + o, 2)])
