"""Learn sample placement among acoustic valleys from independently annotated attempts."""

import argparse
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
from scipy.optimize import minimize
from scipy.special import logsumexp

from narracut import digest
from narracut.asr.utterances import levels
from narracut.learning.repairs import annotations, quiet_edge
from narracut.learning.verifier import read
from narracut.review.listen import save


def valleys(db, frame, resume):
    """Score possible 5 ms bins around a word timestamp. No candidate over voiced audio."""
    mid = round(frame / 240)
    bins = np.arange(max(0, mid - 16), min(len(db), mid + 17))
    bins = bins[db[bins] < -36]

    def energy(offset):
        return db[(bins + offset).clip(0, len(db) - 1)].clip(-80, -15).astype(float)

    d = (bins * 240 + 120 - frame) / 1920
    e = energy(0)
    left = np.mean([energy(-i) for i in (1, 2, 3)], axis=0)
    right = np.mean([energy(i) for i in (1, 2, 3)], axis=0)
    x = np.column_stack(
        [
            d,
            d**2,
            d * resume,
            abs(d),
            e / 10,
            (left + right) / 20,
            (left - right) / 10,
            (e - np.minimum(left, right)) / 10,
            (energy(6) - energy(-6)) / 10,
        ]
    )
    return bins * 240 + 120, x


def learn(rows):
    """Conditional likelihood gives each annotated endpoint equal weight."""

    def loss(beta):
        value = 0.5 * beta @ beta
        grad = beta.copy()
        for _, _, _, _, x, y in rows:
            z = x @ beta
            lognorm = logsumexp(z)
            value += lognorm - y @ z
            grad += x.T @ (np.exp(z - lognorm) - y)
        return value, grad

    result = minimize(loss, np.zeros(rows[0][4].shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def select(db, frame, resume, coef):
    points, x = valleys(db, frame, resume)
    return int(points[np.argmax(x @ coef)]) if len(points) else None


def examples(spec, doc, db):
    list(annotations(spec, doc))
    for row in doc["rows"]:
        if row["action"] != "remove":
            continue
        i = row["unit"]
        words = spec["parts"][i]["words"]
        for side, word in enumerate((row["first"], row["resume"])):
            if not word:
                continue
            frame = words[word][0]
            target = row["cut"][side]
            points, x = valleys(db, frame, side)
            if not len(points):
                yield i, side, frame, target, x, None
                continue
            y = -0.5 * ((points - target) / 480) ** 2
            yield i, side, frame, target, x, np.exp(y - logsumexp(y))


def summary(errors):
    values = np.asarray([abs(e) / 48 for e in errors if e is not None])
    return {
        "evaluated": len(values),
        "abstained": len(errors) - len(values),
        "within_10ms": int(np.sum(values <= 10)),
        "within_20ms": int(np.sum(values <= 20)),
        "median_ms": float(np.median(values)) if len(values) else None,
        "mean_ms": float(np.mean(values)) if len(values) else None,
        "max_ms": float(np.max(values)) if len(values) else None,
    }


def fit(source, utterances, labels, out):
    spec, doc = read(utterances), read(labels)
    if not (
        digest(source) == spec["source_sha256"] == doc["source"]
        and digest(utterances) == doc["utterances"]
        and doc["session"].strip()
    ):
        raise ValueError("Wrong audio, session or alignment")
    with sf.SoundFile(source) as f:
        if f.samplerate != 48000 or f.frames != spec["frames"] or f.subtype != "PCM_16":
            raise ValueError("Invalid training source")
        db = levels(f)
    rows = list(examples(spec, doc, db))
    usable = [r for r in rows if r[-1] is not None]
    if any(len({r[0] for r in usable if r[1] == side}) < 2 for side in (0, 1)):
        raise ValueError("Need at least two utterances with each endpoint type")
    baseline = []
    predicted = []
    for group in sorted({r[0] for r in rows}):
        training = [r for r in usable if r[0] != group]
        coef = learn(training)
        for i, side, frame, target, _, _ in rows:
            if i != group:
                continue
            offset = int(np.median([r[3] - r[2] for r in training if r[1] == side]))
            a = quiet_edge(db, frame + offset)
            b = select(db, frame, side, coef)
            baseline.append(a - target if a is not None else None)
            predicted.append(b - target if b is not None else None)
    result = {
        "source": doc["source"],
        "session": doc["session"],
        "labels": digest(labels),
        "utterances": doc["utterances"],
        "code": digest(Path(__file__)),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "available": len(rows),
        "trained": len(usable),
        "groups": len({r[0] for r in rows}),
        "coef": learn(usable).tolist(),
        "leave_one_utterance_out": {
            "offset": summary(baseline),
            "waveform": summary(predicted),
        },
        "scope": "Experimental placement only. Assisted annotations on one recording. Neither target endpoints nor safety are guaranteed.",
    }
    out.mkdir(parents=True)
    save(out / "model.json", result)
    print(result["leave_one_utterance_out"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "utterances", "labels", "out"):
        p.add_argument(key, type=Path)
    fit(**vars(p.parse_args()))
