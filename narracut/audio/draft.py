"""Conservative, unapproved first pass using only raw audio and listening cues."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest, write_spans
from narracut.audio.edit_map import write_timeline
from narracut.review.listen import save, validate
from narracut.review.preflight import words


def load_report(path, source, mode):
    data = json.loads(path.read_text(encoding="utf-8"))
    info = sf.info(source)
    if (
        data["sha256"] != digest(source)
        or data["mode"] != mode
        or data["rate"] != info.samplerate
        or data["frames"] != info.frames
    ):
        raise ValueError("Wrong listening report")
    pos = 0
    for p in data["parts"]:
        if not (
            p["start"] == pos
            and p["rate"] == data["rate"]
            and 0 <= p["origin"] <= pos < p["stop"] <= p["end"] <= info.frames
        ):
            raise ValueError("Listening gap or overlap")
        validate(p["result"], (p["end"] - p["origin"]) / p["rate"])
        pos = p["stop"]
    if pos != info.frames:
        raise ValueError("Incomplete review")
    return data


def events(report):
    for p in report["parts"]:
        for t, kind, reason in p["result"]["eventos"]:
            frame = p["origin"] + round(t * p["rate"])
            if p["start"] <= frame < p["stop"]:
                yield frame, kind, reason


def breaths(source):
    # Both channels must stay quiet. Windows and boundaries are in source frames.
    with sf.SoundFile(source) as f:
        step = f.samplerate // 100
        levels = []
        for x in f.blocks(step * 3000, dtype="float32", always_2d=True):
            x = x[: len(x) // step * step].reshape(-1, step, f.channels)
            levels.append(np.mean(x * x, axis=1).max(axis=1))
    quiet = np.concatenate(levels) < 10 ** (-40 / 10)
    gaps = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    return [(int(a * step), int(b * step)) for a, b in gaps if b - a >= 9]


def propose(report, cues):
    rate = report["rate"]
    if cues["source_sha256"] != report["sha256"]:
        raise ValueError("Wrong listening cues")
    gaps = breaths(report["source"])
    takes = [(t, reason) for t, kind, reason in events(report) if kind == "toma"]
    risk = [t for t, kind, _ in events(report) if kind in ("duda", "instruccion")]
    starts = np.array([a for a, b in gaps])
    ends = np.array([b for a, b in gaps])

    def nearby(t):
        i = int(np.searchsorted(starts, t + int(0.08 * rate))) - 1
        if i >= 0 and abs(ends[i] - t) <= rate * 0.45:
            return i
        return None

    candidates = []
    seen = set()
    for block in cues["blocks"]:
        for cue in block["acoustic"]:
            a, b = [round(cue[k] * rate) for k in ("first_s", "second_s")]
            if (a, b) in seen or cue["similarity"] < 0.84:
                continue
            seen.add((a, b))
            i, j = nearby(a), nearby(b)
            if (
                i is None
                or j is None
                or i >= j
                or abs((ends[j] - ends[i]) - (b - a)) > rate * 0.16
            ):
                continue
            match = min(takes, key=lambda row: abs(row[0] - a), default=None)
            if (
                not match
                or abs(match[0] - a) > rate * 0.6
                or any(a - rate < t < b + rate for t in risk)
            ):
                continue
            old, _, new = match[1].partition("→")
            before, after = words(old), words(new)
            if not before or not after or before[0] != after[0]:
                continue
            # A different nearby restart can create a spurious similarity peak.
            if any(
                t != match[0] and a - rate * 2 < t < b + rate * 0.4 for t, _ in takes
            ):
                continue
            # Keep the tail of the second pause so consonants are not clipped.
            left = gaps[i][0] + round(0.065 * rate)
            right = gaps[j][1] - round(0.045 * rate)
            if left < right:
                candidates.append((left, right, match[1]))
    cuts = []
    for a, b, reason in sorted(candidates):
        if cuts and a < cuts[-1][1] + rate * 0.12:
            continue
        cuts.append((a, b, reason))
    for a, b in gaps:
        if b - a < 0.32 * rate or any(a <= v and b >= u for u, v, _ in cuts):
            continue
        cuts.append((a + round(0.09 * rate), b - round(0.06 * rate), "Pausa"))
    return sorted(cuts)


def draft(job, report, out):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    source = Path(state["source"])
    data = load_report(report, source, "raw")
    if data["sha256"] != state["sha256"]:
        raise ValueError("Source changed")
    data["source"] = str(source.resolve())
    cues = json.loads((job / "cues.json").read_text(encoding="utf-8"))
    cuts = propose(data, cues)
    spans = []
    pos = 0
    for a, b, _ in cuts:
        if not pos < a < b < data["frames"]:
            raise ValueError("Invalid draft range")
        spans.append((pos, a))
        pos = b
    spans.append((pos, data["frames"]))
    out.mkdir(parents=True)
    with sf.SoundFile(source) as f:
        write_spans(out, f, spans)
    write_timeline(out, spans, data["rate"])
    save(
        out / "draft.json",
        {
            "status": "unapproved",
            "source_sha256": data["sha256"],
            "listening_sha256": digest(report),
            "cuts": cuts,
            "events": list(events(data)),
            "edit_sha256": digest(out / "edit.wav"),
        },
    )
    print(len(cuts), "cuts", sum(t != "Pausa" for a, b, t in cuts), "take proposals")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    draft(**vars(p.parse_args()))
