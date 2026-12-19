"""Reuse QA only for unchanged PCM, including the entire context of a clip."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.audio.revise import changes
from narracut.review.listen import (
    MODEL,
    QA,
    RequestBudget,
    review,
    save,
    validate,
    version,
)


def remap(start, end, cuts):
    offset = 0
    for a, b, _, delta in changes(cuts):
        if b <= start:
            offset += delta
        elif a < end:
            return None
    return offset


def missing(parts, frames, rate):
    pos = 0
    for p in [*parts, {"start": frames, "stop": frames}]:
        if not pos <= p["start"] <= p["stop"] <= frames:
            raise ValueError("Overlapping QA or invalid range")
        while pos < p["start"]:
            end = min(pos + 23 * rate, p["start"])
            yield pos, end
            pos = end
        pos = p["stop"]


def resume(parent, job, cache, stage, send=False, max_requests=None):
    budget = RequestBudget(max_requests)
    meta = json.loads((job / "revision.json").read_text(encoding="utf-8"))
    old = parent / stage
    new = job / stage
    oldsha = digest(old)
    newsha = digest(new)
    if stage == "voice.wav":
        for folder, sha, edit in [
            (parent, oldsha, meta["parent_sha256"]),
            (job, newsha, meta["edit_sha256"]),
        ]:
            manifest = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
            if manifest["sha256"] != sha or manifest["source_sha256"] != edit:
                raise ValueError("Master mismatch")
    elif oldsha != meta["parent_sha256"] or newsha != meta["edit_sha256"]:
        raise ValueError("Unexpected revision")
    location = cache / oldsha

    prev = location / version(QA) / "23"
    out = cache / newsha / version(QA) / "revision"
    out.mkdir(exist_ok=True, parents=True)
    info = sf.info(new)
    rate = info.samplerate
    parts = []
    prior = parent / (Path(stage).stem + "-qa.json")
    if prior.exists():
        existing = json.loads(prior.read_text(encoding="utf-8"))
        if existing["sha256"] != oldsha or existing["mode"] != "qa":
            raise ValueError("Wrong previous QA report")
        candidates = [(prior, item) for item in existing["parts"]]
    else:
        candidates = [
            (path, json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(prev.glob("*-*-*.json"))
        ]
    with sf.SoundFile(old) as f, sf.SoundFile(new) as g:
        if (f.samplerate, f.channels, f.subtype) != (rate, g.channels, g.subtype):
            raise ValueError("Incompatible audio")
        for path, item in candidates:
            a, b = item["origin"], item["end"]
            shift = remap(a, b, meta["cuts"])
            if shift is None:
                continue
            if (
                not 0 <= a <= item["start"] < item["stop"] <= b <= f.frames
                or item["model"] != MODEL
                or item["rate"] != rate
            ):
                raise ValueError("Invalid cached review")
            validate(item["result"], (b - a) / rate)
            f.seek(a)
            g.seek(a - shift)
            if not np.array_equal(
                f.read(b - a, dtype="int32"), g.read(b - a, dtype="int32")
            ):
                continue
            for key in ["origin", "end", "start", "stop"]:
                item[key] -= shift
            item["previous_block"] = item["block"]
            item["block"] = item["start"] // (45 * rate)
            item["reused_from"] = str(path.resolve())
            parts.append(item)
    parts.sort(key=lambda x: x["start"])
    reused = len(parts)
    name = job / (Path(stage).stem + "-qa.json")

    def update():
        ordered = sorted(parts, key=lambda x: x["start"])
        gaps = list(missing(ordered, info.frames, rate))
        report = {
            "source": str(new.resolve()),
            "sha256": newsha,
            "mode": "qa",
            "rate": rate,
            "frames": info.frames,
            "reused": reused,
            "covered_frames": sum(p["stop"] - p["start"] for p in ordered),
            "pending": gaps,
            "parts": ordered,
            "complete": not gaps,
        }
        save(name, report)
        return gaps

    gaps = list(missing(parts, info.frames, rate))
    for a, b in gaps:
        block = a // (45 * rate)
        path = out / f"{block:04}-{a}-{b}.json"
        if path.exists() or send:
            parts.extend(review(new, out, QA, info, block, a, b, budget))
            if send:
                update()
    remaining = update()
    print(name, reused, "clips reused", len(remaining), "pending")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ["parent", "job", "cache"]:
        p.add_argument(field, type=Path)
    p.add_argument("stage", choices=["edit.wav", "voice.wav"])
    p.add_argument("--send", action="store_true")
    p.add_argument("--max-requests", type=int)
    resume(**vars(p.parse_args()))
