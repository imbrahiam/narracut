"""Local example-based learning. Derive corrections from the live edit, including undo."""

import json
from bisect import bisect_left
from pathlib import Path

import numpy as np
import soundfile as sf

from .engine import duration

HOME = Path.home() / ".narracut" / "studio" / "learning"


def differences(base, current):
    edges = {}
    for spans, sign in [(base, 1), (current, -1)]:
        for a, b in spans:
            edges[a] = edges.get(a, 0) + sign
            edges[b] = edges.get(b, 0) - sign
    prev = level = 0
    for x in sorted(edges):
        if level:
            yield prev, x, "cortar" if level > 0 else "restaurar"
        level += edges[x]
        prev = x


def features(p, a, b):
    # Relative speech activity, energy, transients, spectral balance and duration.
    with sf.SoundFile(p.source) as f:
        start = max(0, a - p.rate // 4)
        f.seek(start)
        data = f.read(
            min(max(a + p.rate // 2, b) - start, p.rate * 2),
            always_2d=True,
            dtype="float32",
        )
    if len(data) < 64:
        return [0.0] * 6
    x = data[:, data.std(axis=0).argmax()]
    windows = np.array_split(x, 32)
    rms = np.array([np.sqrt(np.mean(w * w)) for w in windows])
    return [
        float(v)
        for v in (
            min(1, (b - a) / p.rate),
            np.mean(rms > 0.01),
            min(1, rms.mean() * 12),
            min(1, rms.std() * 18),
            min(1, np.mean(np.abs(np.diff(x))) * 50),
            np.mean(np.signbit(x[1:]) != np.signbit(x[:-1])),
        )
    ]


def sync(p):
    HOME.mkdir(parents=True, exist_ok=True)
    path = HOME / (p.key + ".json")
    old = json.loads(path.read_text()) if path.exists() else {}
    entries = {}
    marks = sorted((a, reason) for a, b, reason, text in p.queue)

    def add(a, b, action, reason):
        key = f"{a}-{b}-{action}-{reason}"
        entries[key] = old.get(key) or [a, b, action, reason, features(p, a, b)]

    # Tools' cuts (breaths, Astra) are where the person started, not their preference.
    base = p.machine_base() if hasattr(p, "machine_base") else p.base
    starts = {x for x, _ in base if x}
    ends = {y for _, y in base if y < p.total}
    for a, b, action in differences(base, p.spans):
        # Encode the corrected side and the measured delta for similar examples.
        edge = None
        if action == "cortar":
            if (a in starts) != (b in ends):
                edge = (
                    "extender por la derecha"
                    if a in starts
                    else "extender por la izquierda"
                )
        elif (a in ends) != (b in starts):
            edge = (
                "recuperar por la izquierda"
                if a in ends
                else "recuperar por la derecha"
            )
        if edge:
            action += f" ({edge}, {1000 * (b - a) / p.rate:.1f} ms)"
        i = bisect_left(marks, (a,))
        t, r = min(
            marks[max(0, i - 1) : i + 1],
            key=lambda m: abs(m[0] - a),
            default=(a, "libre"),
        )
        add(a, b, action, r if abs(t - a) < p.rate * 3 else "libre")
    for a, b in p.breaths:
        if duration(p.spans, b) - duration(p.spans, a) == b - a:
            add(a, b, "atenuar sin acortar la pausa", "inhalación aislada")
    for index in p.checked:
        a, b, reason, _ = p.queue[int(index)]
        if b == a:
            end = min(p.total, a + p.rate // 2)
            if duration(p.spans, end) - duration(p.spans, a) == duration(
                p.base, end
            ) - duration(p.base, a):
                add(a, b, "mantener montaje", reason)
        elif (
            b > a
            and duration(p.spans, b) - duration(p.spans, a) == b - a
            and duration(p.base, b) - duration(p.base, a) == b - a
        ):
            add(a, b, "conservar", reason)
    if entries != old:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(entries))
        temp.replace(path)


def examples(p, a, b, reason):
    candidates = []
    target = np.asarray(features(p, a, b))
    for path in HOME.glob("*.json"):
        for x, y, action, r, vector in json.loads(path.read_text()).values():
            if path.stem == p.key and x <= b + p.rate and y >= a - p.rate:
                continue
            distance = np.linalg.norm(target - vector) + (0 if r == reason else 0.38)
            if distance < 0.85:
                candidates.append((distance, r, action))
    return [f"{r}: {action}" for _, r, action in sorted(candidates)[:5]]
