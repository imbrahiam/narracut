"""Export half-open sample ranges in playback order for downstream editors."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest, validate


def job_metadata(job):
    """A raw-only plan must describe the same source spans as its timeline."""
    kind = [p for p in (job / "raw.json", job / "revision.json") if p.is_file()]
    if len(kind) != 1:
        raise ValueError("Expected exactly one raw plan or revision")
    meta = json.loads(kind[0].read_text(encoding="utf-8"))
    if kind[0].name == "raw.json":
        path = job / "plan.json"
        plan = json.loads(path.read_text(encoding="utf-8"))
        with (job / "timeline.csv").open(encoding="utf-8") as stream:
            rows = [
                [int(r["source_in_frame"]), int(r["source_out_frame"])]
                for r in csv.DictReader(stream)
            ]
        if (
            digest(path) != meta["plan_sha256"]
            or plan["source_sha256"] != meta["source_sha256"]
            or rows != plan["spans"]
            or digest(job / "timeline.csv") != meta["map_sha256_output"]
        ):
            raise ValueError("Raw plan or timeline changed")
    return meta


def unchanged_pcm(parent, job, f, g):
    """Return the sample offset only when a complete raw-derived window is identical."""
    from bisect import bisect_right

    if not all((folder / "raw.json").is_file() for folder in [parent, job]):
        raise ValueError("Only raw jobs can share audio")
    if job_metadata(parent)["source_sha256"] != job_metadata(job)["source_sha256"]:
        raise ValueError("Wrong raw recording")

    def spans(folder):
        return json.loads((folder / "plan.json").read_text(encoding="utf-8"))["spans"]

    earlier, later = spans(parent), spans(job)
    positions = np.cumsum([0] + [b - a for a, b in earlier]).tolist()
    starts = [a for a, _ in later]
    outputs = np.cumsum([0] + [b - a for a, b in later]).tolist()

    if (f.channels, f.subtype, f.samplerate) != (
        g.channels,
        g.subtype,
        g.samplerate,
    ) or f.subtype not in {"PCM_16", "PCM_24", "PCM_32"}:
        raise ValueError("Incompatible PCM")
    if positions[-1] != f.frames or outputs[-1] != g.frames:
        raise ValueError("Wrong PCM length")

    def offset(a, b):
        if not 0 <= a < b <= f.frames:
            raise ValueError("Invalid PCM window")
        i = bisect_right(positions, a) - 1
        source = earlier[i][0] + a - positions[i]
        j = bisect_right(starts, source) - 1
        if j < 0 or source >= later[j][1]:
            return None
        delta = outputs[j] + source - starts[j] - a
        if b + delta > g.frames:
            return None
        f.seek(a)
        g.seek(a + delta)
        if np.array_equal(f.read(b - a, dtype="int32"), g.read(b - a, dtype="int32")):
            return delta
        return None

    return offset


def export(job, origin=0):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    source = Path(state["source"])
    if digest(source) != state["sha256"]:
        raise ValueError("Source changed")
    with sf.SoundFile(source) as f:
        spans = validate(state, f)
        rate = f.samplerate
    return write_timeline(job, spans, rate, origin)


def write_timeline(job, spans, rate, origin=0):
    offset = round(origin * rate)
    pos = 0
    rows = []
    for i, (a, b) in enumerate(spans):
        rows.append(
            [
                i + 1,
                offset + a,
                offset + b,
                pos,
                pos + b - a,
                round((offset + a) / rate, 6),
                round(pos / rate, 6),
                round((pos + b - a) / rate, 6),
            ]
        )
        pos += b - a
    if (
        json.loads((job / "joins.json").read_text(encoding="utf-8")) != [r[3] for r in rows[1:]]
        or sf.info(job / "edit.wav").frames != pos
    ):
        raise ValueError("Timeline does not match render")
    if (job / "voice.wav").exists():
        report = json.loads((job / "voice.json").read_text(encoding="utf-8"))
        if (
            report["source_sha256"] != digest(job / "edit.wav")
            or report["sha256"] != digest(job / "voice.wav")
            or sf.info(job / "voice.wav").frames != pos
        ):
            raise ValueError("Master changed")
    with (job / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "span",
                "source_in_frame",
                "source_out_frame",
                "output_in_frame",
                "output_out_frame",
                "source_in_s",
                "output_in_s",
                "output_out_s",
            ]
        )
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--origin", type=float, default=0)
    print(export(**vars(p.parse_args())), "spans")
