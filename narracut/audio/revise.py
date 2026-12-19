"""Apply documented corrections to an aligned draft, rebuilding from source PCM."""

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

from narracut import digest, write_spans
from narracut.audio.edit_map import write_timeline
from narracut.review.listen import save


def unpack(change):
    """Old cuts are triples. A fourth field inserts an original source range."""
    a, b, reason, *extra = change
    if len(extra) > 1 or not isinstance(reason, str) or not reason.strip():
        raise ValueError("Invalid correction")
    replacement = None
    if extra:
        x, y = extra[0]
        if not (type(x) is type(y) is int and 0 <= x < y):
            raise ValueError("Invalid restoration")
        replacement = (x, y)
    return a, b, reason, replacement


def changes(cuts):
    """Iterate corrections with signed net duration removed, in parent coordinates."""
    prev = -1
    for change in cuts:
        a, b, reason, replacement = unpack(change)
        if not (type(a) is type(b) is int and prev < a <= b and (b > a or replacement)):
            raise ValueError("Invalid correction")
        yield (
            a,
            b,
            reason,
            b - a - (replacement[1] - replacement[0] if replacement else 0),
        )
        prev = b


def subtract(spans, cuts):
    length = sum(b - a for a, b in spans)
    expected = length - sum(delta for *_, delta in changes(cuts))
    result = []

    def add(x, y):
        if x < 0 or x >= y or (result and x < result[-1][1]):
            raise ValueError("Invalid source order or reused audio")
        if result and x == result[-1][1]:
            result[-1] = (result[-1][0], y)
        else:
            result.append((x, y))

    def keep(left, right):
        pos = 0
        for x, y in spans:
            end = pos + y - x
            lo, hi = max(pos, left), min(end, right)
            if lo < hi:
                add(x + lo - pos, x + hi - pos)
            if end >= right:
                break
            pos = end

    cursor = 0
    for cut in cuts:
        a, b, _, replacement = unpack(cut)
        if b > length:
            raise ValueError("Correction outside audio")
        keep(cursor, a)
        if replacement:
            add(*replacement)
        cursor = b
    keep(cursor, length)
    if not result or sum(b - a for a, b in result) != expected:
        raise ValueError("Invalid output length")
    return result


def revise(parent, corrections, out):
    previous = parent / "revision.json"
    meta = json.loads(
        (previous if previous.exists() else parent / "conform.json").read_text(encoding="utf-8")
    )
    raw_sha = meta["source_sha256"] if previous.exists() else meta["sha256"]
    if (
        previous.exists()
        and digest(parent / "timeline.csv") != meta["map_sha256_output"]
    ):
        raise ValueError("Parent map changed")
    raw = Path(meta["source"])
    if digest(raw) != raw_sha or digest(parent / "edit.wav") != meta["edit_sha256"]:
        raise ValueError("Draft or source changed")
    with (parent / "timeline.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    spans = [(int(r["source_in_frame"]), int(r["source_out_frame"])) for r in rows]
    cuts = json.loads(corrections.read_text(encoding="utf-8"))
    if cuts["parent_sha256"] != meta["edit_sha256"] or cuts["map_sha256"] != digest(
        parent / "timeline.csv"
    ):
        raise ValueError("Wrong correction version")
    result = subtract(spans, cuts["cuts"])
    with sf.SoundFile(raw) as f:
        if result[-1][1] > f.frames or any(
            b - a <= 2 * round(0.003 * f.samplerate) for a, b in result
        ):
            raise ValueError("Invalid source range or too short for fades")
        out.mkdir(parents=True)
        write_spans(out, f, result)
        write_timeline(out, result, f.samplerate)
    save(
        out / "revision.json",
        {
            **cuts,
            "source": str(raw),
            "source_sha256": raw_sha,
            "parent": str(parent.resolve()),
            "edit_sha256": digest(out / "edit.wav"),
            "map_sha256_output": digest(out / "timeline.csv"),
            "status": "pending final QA",
            "frames": sf.info(out / "edit.wav").frames,
        },
    )
    print(len(result), "spans", sf.info(out / "edit.wav").duration, "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("corrections", type=Path)
    p.add_argument("out", type=Path)
    revise(**vars(p.parse_args()))
