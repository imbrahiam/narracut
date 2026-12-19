"""Offline QA of a rendered revision, both channels, all spans and joins."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.audio.edit_map import job_metadata
from narracut.review.listen import save


def verify_edges(src, edit, a, b, p, q, fade):
    """Check the renderer's PCM16 quantization, including both 3 ms envelopes."""
    for start, offset, gain in (
        (a, p, np.linspace(0, 1, fade) if a or p else np.ones(fade)),
        (
            b - fade,
            q - fade,
            np.arange(fade)[::-1] / (fade - 1)
            if b < src.frames or q < edit.frames
            else np.ones(fade),
        ),
    ):
        src.seek(start)
        edit.seek(offset)
        x = src.read(fade, dtype="int16", always_2d=True)
        y = edit.read(fade, dtype="int16", always_2d=True)
        # libsndfile rounds through signed 32-bit PCM before taking the high bits.
        expected = np.rint(x * gain[:, None] * 65536).astype(np.int64) >> 16
        if len(x) != fade or not np.array_equal(expected, y):
            raise ValueError(f"Fade PCM mismatch at {offset}")


def audit(job):
    revision = job_metadata(job)
    voice = json.loads((job / "voice.json").read_text(encoding="utf-8"))
    raw = Path(revision["source"])
    for path, sha in [
        (raw, revision["source_sha256"]),
        (job / "edit.wav", revision["edit_sha256"]),
        (job / "timeline.csv", revision["map_sha256_output"]),
        (job / "voice.wav", voice["sha256"]),
    ]:
        if digest(path) != sha:
            raise ValueError(f"File changed: {path.name}")
    if voice["source_sha256"] != revision["edit_sha256"]:
        raise ValueError("Wrong master")
    with (job / "timeline.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    joins = json.loads((job / "joins.json").read_text(encoding="utf-8"))
    if joins != [int(r["output_in_frame"]) for r in rows[1:]]:
        raise ValueError("Join list mismatch")
    pos = last = interior = 0
    max_step = 0
    with (
        sf.SoundFile(raw) as src,
        sf.SoundFile(job / "edit.wav") as edit,
        sf.SoundFile(job / "voice.wav") as master,
    ):
        if not (
            src.samplerate == edit.samplerate == master.samplerate == 48000
            and src.channels == edit.channels == master.channels
            and edit.subtype == src.subtype == "PCM_16"
            and master.subtype == "PCM_24"
        ):
            raise ValueError("Audio format mismatch")
        fade = 144
        for row in rows:
            a, b, p, q = [
                int(row[k])
                for k in (
                    "source_in_frame",
                    "source_out_frame",
                    "output_in_frame",
                    "output_out_frame",
                )
            ]
            if not (last <= a < b <= src.frames and p == pos and b - a == q - p):
                raise ValueError("Reused source audio or invalid timeline")
            if p:
                master.seek(p - 1)
                step = np.max(np.abs(np.diff(master.read(2, always_2d=True), axis=0)))
                max_step = max(max_step, float(step))
                edit.seek(p - 1)
                if np.any(edit.read(2, dtype="int16")):
                    raise ValueError(f"Open fade at {p}")
            verify_edges(src, edit, a, b, p, q, fade)
            src.seek(a + fade)
            edit.seek(p + fade)
            left = b - a - 2 * fade
            if left <= 0:
                raise ValueError("Span shorter than fades")
            while left:
                n = min(left, 480000)
                if not np.array_equal(
                    src.read(n, dtype="int16"), edit.read(n, dtype="int16")
                ):
                    raise ValueError(f"PCM mismatch at {p}")
                interior += n
                left -= n
            pos = q
            last = b
        if not (
            pos == edit.frames == master.frames == voice["frames"] == revision["frames"]
        ):
            raise ValueError("Duration mismatch")
        if (
            abs(voice["after"]["i"] - voice["target_lufs"]) > 0.2
            or voice["after"]["tp"] > voice["ceiling_dbtp"]
        ):
            raise ValueError("Loudness mismatch")
        summary = {
            "edit_sha256": revision["edit_sha256"],
            "master_sha256": voice["sha256"],
            "frames": pos,
            "seconds": pos / master.samplerate,
            "channels": master.channels,
            "rate": master.samplerate,
            "subtype": master.subtype,
            "source_reuse_frames": 0,
            "source_pcm_verified_frames": interior,
            "edge_pcm_verified_frames": pos - interior,
            "joins_checked": len(joins),
            "max_master_join_step": max_step,
            "loudness": voice["after"],
            "scope": "technical checks only",
        }
        save(job / "audit.json", summary)
        return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    print(audit(**vars(p.parse_args())))
