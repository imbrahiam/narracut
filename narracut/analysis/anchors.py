"""Find approximate correspondences, never edit points."""

import numpy as np


def features(name):
    x = np.load(f"work/{name}.npy")
    x -= x.mean(0)
    x /= x.std(0)
    return x


def patches(x, starts):
    p = x[starts[:, None] + np.arange(50)].reshape(len(starts), 10, 5, 13).mean(2)
    p -= p.mean(1, keepdims=True)
    p = p.reshape(len(p), -1)
    return p / np.maximum(1e-6, np.linalg.norm(p, axis=1, keepdims=True))


def match():
    a, b = features("bruto"), features("LIMPIO")
    starts = np.arange(0, len(a) - 50, 3)
    index = patches(a, starts)
    t = np.arange(0, len(b) - 50, 50)
    out = []
    for group in np.array_split(t, 40):
        q = patches(b, group)
        scores = q @ index.T
        best = starts[scores.argmax(1)]
        candidates = np.clip(best[:, None] + np.arange(-3, 4), 0, len(a) - 50)
        sim = np.einsum(
            "ij,ikj->ik", q, patches(a, candidates.ravel()).reshape(len(q), 7, -1)
        )
        out.extend(
            zip(
                group / 50,
                candidates[np.arange(len(q)), sim.argmax(1)] / 50,
                sim.max(1),
            )
        )
    x, y, s = np.array(out).T
    good = s >= 0.80
    supported = np.zeros_like(good)
    for d in range(1, 6):
        delta = y[d:] - y[:-d]
        ok = good[d:] & good[:-d] & (delta >= d - 0.08) & (delta < d + 15)
        supported[d:] |= ok
        supported[:-d] |= ok
    np.savetxt(
        "reports/anchors.csv",
        np.c_[x, y, s, supported],
        fmt=["%d", "%.2f", "%.4f", "%d"],
        delimiter=",",
        header="clean_s,raw_s,similarity,supported",
        comments="",
    )
    print(len(x), supported.sum(), np.percentile(s, [10, 50, 90]))


if __name__ == "__main__":
    match()
