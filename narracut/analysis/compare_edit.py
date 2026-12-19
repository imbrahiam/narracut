"""Score a frozen raw edit against a reference on the source clock, never emitting cut times."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.utterances import levels
from narracut.audio.edit_map import job_metadata


def cover(rows, size, frames):
    mask = np.zeros(size, bool)
    for a, b in rows:
        if not 0 <= a < b <= frames:
            raise ValueError("Invalid span")
        mask[(a + 120) // 240 : (b + 120) // 240] = True
    return mask


def score(actual, expected, active):
    both = actual & expected & active

    def summarize(x):
        pairs = np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2)
        return {
            "seconds": round(float(x.sum()) / 200, 3),
            "runs_over_250ms": int(sum(b - a >= 50 for a, b in pairs)),
        }

    return {
        "kept_active_pct": round(
            100 * both.sum() / max(1, (active & expected).sum()), 3
        ),
        "matching_active_pct": round(
            100 * both.sum() / max(1, (active & actual).sum()), 3
        ),
        "only_in_reference": summarize(expected & active & ~actual),
        "only_in_edit": summarize(actual & active & ~expected),
    }


def evaluate(job, reference):
    raw = job_metadata(job)
    plan = json.loads((job / "plan.json").read_text(encoding="utf-8"))
    meta = json.loads((reference / "conform.json").read_text(encoding="utf-8"))
    source = Path(raw["source"])
    if not (
        digest(source)
        == raw["source_sha256"]
        == plan["source_sha256"]
        == meta["sha256"]
        and digest(job / "plan.json") == raw["plan_sha256"]
        and digest(job / "edit.wav") == raw["edit_sha256"]
        and digest(job / "timeline.csv") == raw["map_sha256_output"]
        and digest(Path(meta["reference"])) == meta["reference_sha256"]
    ):
        raise ValueError("Source, render or reference mismatch")
    with sf.SoundFile(source) as f:
        if f.samplerate != 48000:
            raise ValueError("Expected 48 kHz")
        db = levels(f)
        frames = f.frames
    with (reference / "timeline.csv").open(encoding="utf-8") as stream:
        rows = [
            (int(r["source_in_frame"]), int(r["source_out_frame"]))
            for r in csv.DictReader(stream)
        ]
    if len(rows) != meta["spans"] or sum(b - a for a, b in rows) != meta["frames"]:
        raise ValueError("Incomplete reference map")
    ref = cover(rows, len(db), frames)
    result = cover(plan["spans"], len(db), frames)
    return {
        "plan": raw["plan_sha256"],
        "reference": meta["reference_sha256"],
        "edit_seconds": raw["frames"] / 48000,
        "reference_seconds": meta["frames"] / 48000,
        "reference_map_sha256": digest(reference / "timeline.csv"),
        "reference_seconds_unique": float(ref.sum() / 200),
        "activity_above_minus35": score(result, ref, db > -35),
        "activity_above_minus25": score(result, ref, db > -25),
        "scope": "5 ms source coverage, duplicate reference ranges counted once. Not semantic accuracy.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("reference", type=Path)
    print(json.dumps(evaluate(**vars(p.parse_args())), indent=2))
