"""Learn which pauses between words a human editor cuts (mostly inhales) and apply them.

The word-level models never see the audio between words, so breath removal is learnt
separately: one row per gap between consecutive ASR words, with level, spectral shape
and timing features. Labels come from a partial human reference (`partial_reference`):
a gap is cut when a confirmed cut lies inside it, kept when a confirmed keep covers it.
Gaps next to content cuts stay unlabelled. Cut edges use the editor's median distance
from the surrounding word edges.

    python -m narracut.learning.breath_cuts fit UTTERANCES AUDIO LABELS.json MODEL.json
    python -m narracut.learning.breath_cuts apply MODEL.json UTTERANCES AUDIO PROJECT \
        --after 330
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import minimize

FEATURES = ("dur", "dbmax", "dbmean", "db90", "loud", "loud_s", "rel", "flat", "hi", "lo", "zcr", "punct", "cap")
SHORTEST, LONGEST = 0.06, 2.5  # gap durations considered, in seconds
LOUD = -3  # dB above the louder neighbouring word: a sound, not an inhale
TAIL_SECONDS = 0.025  # remove the short breath tail left after the learned edge


def levels(seg, frame):
    n = len(seg) // frame
    if n == 0:
        return np.array([-90.0])
    fr = seg[: n * frame].reshape(n, frame)
    return 20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-6)


def spectrum(seg, rate):
    size = 512 if rate <= 16000 else 1024 if rate <= 24000 else 2048
    if len(seg) < size:
        seg = np.pad(seg, (0, size - len(seg)))
    hop = size // 2
    n = (len(seg) - size) // hop + 1
    fr = np.stack([seg[i * hop : i * hop + size] for i in range(n)]) * np.hanning(size)
    power = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-12
    freq = np.fft.rfftfreq(size, 1 / rate)
    flat = np.exp(np.log(power).mean(1)) / power.mean(1)
    total = power.sum(1)
    hi = power[:, freq > 2000].sum(1) / total
    lo = power[:, freq < 300].sum(1) / total
    w = total / total.sum()
    return float((flat * w).sum()), float((hi * w).sum()), float((lo * w).sum())


def gaps(words, audio, rate, scale=1):
    """One feature row per gap between consecutive words.

    `words` are (start, end, text) in unit samples; `audio` is mono at `rate`, where one
    audio sample is `scale` unit samples. Row bounds stay in unit samples.
    """
    words = sorted(words)
    frame = rate // 100
    rows = []
    for (a0, a1, t0), (b0, b1, t1) in zip(words, words[1:]):
        s, e = a1 // scale, b0 // scale
        if not SHORTEST * rate <= e - s <= LONGEST * rate:
            continue
        g = audio[s:e]
        d = levels(g, frame)
        around = max(levels(audio[a0 // scale : s], frame).mean(), levels(audio[e : b1 // scale], frame).mean())
        flat, hi, lo = spectrum(g, rate)
        loud = d > -50
        rows.append({
            "start": int(a1), "end": int(b0), "dur": (e - s) / rate,
            "dbmax": float(d.max()), "dbmean": float(d.mean()), "db90": float(np.percentile(d, 90)),
            "loud": float(loud.mean()), "loud_s": float(loud.sum() / 100), "rel": float(d.max() - around),
            "flat": flat, "hi": hi, "lo": lo,
            "zcr": float((np.abs(np.diff(np.sign(g))) > 0).mean()) if len(g) > 1 else 0.0,
            "punct": float(t0.strip()[-1:] in ".,;:?!…"), "cap": float(t1.strip()[:1].isupper()),
        })
    return rows


def label(rows, intervals, scale=1, slack=0.05, rate=16000):
    """Human labels per gap from partial_reference intervals [(a, b, 0 keep | 1 cut | -1)].

    Interval times are in reference samples; one reference sample is `scale` unit
    samples. Returns labels (1 cut, 0 keep, -1 unknown) and the human cut per cut gap.
    """
    iv = np.asarray(intervals, dtype=np.int64)
    ends = iv[:, 1]
    tol = slack * rate
    y, cuts = [], []
    for r in rows:
        s, e = r["start"] / scale, r["end"] / scale
        k = int(np.searchsorted(ends, s - tol, side="right"))
        cut = keep = 0.0
        lo = hi = None
        while k < len(iv) and iv[k, 0] < e + tol:
            a, b, kind = iv[k]
            inter = max(0.0, min(e, b) - max(s, a))
            if kind == 1:
                cut += inter
                lo = a if lo is None else lo
                hi = b
            elif kind == 0:
                keep += inter
            k += 1
        inside = lo is not None and lo >= s - tol and hi <= e + tol
        if cut >= 0.06 * rate and inside:
            y.append(1)
            cuts.append((int(lo * scale), int(hi * scale)))
        elif cut == 0 and keep >= 0.9 * (e - s):
            y.append(0)
            cuts.append(None)
        else:
            y.append(-1)
            cuts.append(None)
    return np.array(y), cuts


def matrix(rows):
    x = np.array([[r[f] for f in FEATURES] for r in rows], dtype=np.float64)
    dur = x[:, 0:1]
    return np.c_[x, np.log(dur), np.minimum(dur, 0.4)]


def fit(rows, y, cuts, l2=1.0):
    known = y >= 0
    x, t = matrix([r for r, k in zip(rows, known) if k]), y[known].astype(np.float64)
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = np.c_[(x - mu) / sd, np.ones(len(x))]

    def loss(w):
        p = 1 / (1 + np.exp(-(z @ w)))
        value = -(t * np.log(p + 1e-9) + (1 - t) * np.log(1 - p + 1e-9)).sum() + l2 * (w[:-1] ** 2).sum()
        return value, z.T @ (p - t) + np.r_[2 * l2 * w[:-1], 0]

    w = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    done = [(r, c) for r, c in zip(rows, cuts) if c]
    return {
        "features": list(FEATURES),
        "mean": mu.tolist(), "scale": sd.tolist(), "weights": w.tolist(),
        # Median distance of the human cut from the previous word's end and the next
        # word's start, in unit samples.
        "after_word": float(np.median([c[0] - r["start"] for r, c in done])) if done else 0.0,
        "before_word": float(np.median([r["end"] - c[1] for r, c in done])) if done else 0.0,
        "counts": {"cut": int((y == 1).sum()), "keep": int((y == 0).sum()), "unknown": int((y < 0).sum())},
    }


def predict(model, rows):
    if not rows:
        return np.zeros(0)
    z = (matrix(rows) - np.array(model["mean"])) / np.array(model["scale"])
    return 1 / (1 + np.exp(-(np.c_[z, np.ones(len(z))] @ np.array(model["weights"]))))


def bounds(model, row, shortest):
    a = int(row["start"] + model["after_word"])
    b = int(row["end"] - model["before_word"])
    return (a, b) if b - a >= shortest else None


def kept_audio(spans, starts, a, b):
    k = int(np.searchsorted(starts, b, side="left"))
    return sum(max(0, min(b, y) - max(a, x)) for x, y in spans[max(0, k - 2) : k + 1])


def apply(model, rows, spans, after=0, sure=0.9, doubt=0.5, shortest=0, protect=(), tail=0):
    """Add confident breath cuts to `spans` (kept intervals) after `after`.

    Only a gap's own audio is cut, so a neighbouring content cut is harmless. Returns the
    new spans, the applied cuts and review items (a, b, probability, kind): doubtful
    breaths, and loud sounds without words that the editor cut about half the time.
    Gaps touching a `protect` interval (audio a person already edited) are left alone.
    """
    from narracut.studio.engine import modify

    p = predict(model, rows)
    starts = [a for a, _ in spans]
    applied, review, out = [], [], list(spans)
    for r, q in zip(rows, p):
        if r["start"] < after or any(a < r["end"] and r["start"] < b for a, b in protect):
            continue
        if q < doubt:
            if r["rel"] > LOUD and r["dur"] >= 0.12 and kept_audio(spans, starts, r["start"], r["end"]) >= shortest:
                review.append((r["start"], r["end"], float(q), "sonido"))
            continue
        cut = bounds(model, r, shortest)
        if cut and tail:
            # The classifier finds the gap, while the human labels often include
            # a small airy tail at its end. Stay inside the gap so no consonant
            # from the following word can be removed.
            cut = (cut[0], min(int(r["end"]), cut[1] + tail))
        if cut is None or kept_audio(spans, starts, *cut) < shortest:
            continue
        if q >= sure:
            applied.append((*cut, float(q)))
            out = modify(out, cut[0], cut[1], False)
        else:
            review.append((*cut, float(q), "respiración"))
    return out, applied, review


def edits(base, spans):
    """Intervals whose kept state differs between two span lists."""
    points = sorted({x for s in (*base, *spans) for x in s})

    def kept(sp, t):
        k = int(np.searchsorted([a for a, _ in sp], t, side="right")) - 1
        return k >= 0 and sp[k][0] <= t < sp[k][1]

    return [(a, b) for a, b in zip(points, points[1:]) if kept(base, (a + b) / 2) != kept(spans, (a + b) / 2)]


def read_words(utterances):
    parts = json.loads(Path(utterances).read_text(encoding="utf-8"))["parts"]
    return [(int(w[0]), int(w[1]), w[2]) for p in parts for w in p["words"]]


def load_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return audio.mean(1), rate


def run_fit(utterances, audio_path, labels_path, out):
    audio, rate = load_audio(audio_path)
    ref = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    scale = ref["units_rate"] // rate
    rows = gaps(read_words(utterances), audio, rate, scale)
    y, cuts = label(rows, ref["intervals"], ref["units_rate"] // ref["rate"], rate=ref["rate"])
    model = fit(rows, y, cuts)
    model.update(units_rate=ref["units_rate"], labels=labels_path.name)
    out.write_text(json.dumps(model, indent=1), encoding="utf-8")
    return model


def run_apply(model_path, utterances, audio_path, project, after, sure, doubt):
    """Write breath cuts into a Sona project and list doubtful gaps for review.

    Close the project in Sona first. The previous studio.json and pendientes.csv are
    kept with a .antes suffix.
    """
    from narracut.studio.engine import Project

    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    audio, rate = load_audio(audio_path)
    rows = gaps(read_words(utterances), audio, rate, model["units_rate"] // rate)
    old = Project(project)
    root = Path(project)
    margin = 3 * old.rate
    protect = [(a - margin, b + margin) for a, b in edits(old.base, old.spans)]
    new, applied, review = apply(
        model, rows, old.spans, round(after * old.rate), sure, doubt,
        round(0.05 * old.rate), protect, round(TAIL_SECONDS * model["units_rate"])
    )
    pending = root / "pendientes.csv"
    with pending.open(encoding="utf-8") as f:
        items = list(csv.DictReader(f))
        fields = list(items[0]) if items else []
    text = {
        "respiración": "Posible respiración · corta si se oye aire",
        "sonido": "Sonido sin texto · corta si no es parte de la frase",
    }
    for a, b, q, kind in review:
        items.append({
            "unidad": "", "riesgo": kind, "inicio_original_s": round(a / old.rate, 3),
            "fin_original_s": round(b / old.rate, 3), "posicion_montaje_s": "",
            "texto": text[kind], "decision": "",
        })
    keep_checked = {tuple(old.queue[int(i)][:3]): v for i, v in old.checked.items()}
    for path in (root / "studio.json", pending):
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".antes"))
    # Cascade queues have no end column; interval items need one.
    fields = fields or ["unidad", "riesgo", "inicio_original_s", "fin_original_s",
                        "posicion_montaje_s", "texto", "decision"]
    fields += [k for row in items for k in row if k not in fields]
    fields = list(dict.fromkeys(fields))
    tmp = pending.with_name(pending.name + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(items)
    tmp.replace(pending)
    (root / "studio.json").unlink(missing_ok=True)  # the queue changed, so the key changes
    p = Project(project)
    checked = {str(i): keep_checked[tuple(q[:3])] for i, q in enumerate(p.queue) if tuple(q[:3]) in keep_checked}
    p.commit(new, checked, old.breaths, old.reopened)
    machine = root / "automatico.json"
    record = json.loads(machine.read_text(encoding="utf-8")) if machine.exists() else {"cuts": []}
    record["cuts"] += [[a, b] for a, b, _ in applied]
    record["note"] = "Cuts applied by breath_cuts; corrections treats them as part of the base."
    machine.write_text(json.dumps(record), encoding="utf-8")
    return {"applied": len(applied), "review": len(review),
            "removed_s": round(sum(b - a for a, b, _ in applied) / old.rate, 1), "items": len(p.queue)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    for name in ("utterances", "audio", "labels", "out"):
        f.add_argument(name, type=Path)
    a = sub.add_parser("apply")
    for name in ("model", "utterances", "audio", "project"):
        a.add_argument(name, type=Path)
    a.add_argument("--after", type=float, default=0.0, help="Leave gaps before this source second alone")
    a.add_argument("--sure", type=float, default=0.9, help="Cut gaps at or above this probability")
    a.add_argument("--doubt", type=float, default=0.5, help="List gaps from this probability for review")
    args = ap.parse_args()
    if args.cmd == "fit":
        m = run_fit(args.utterances, args.audio, args.labels, args.out)
        print(json.dumps(m["counts"]))
    else:
        print(json.dumps(run_apply(args.model, args.utterances, args.audio, args.project,
                                   args.after, args.sure, args.doubt)))
