"""Local, non-destructive editor for one PCM16 WAV per job."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def init(source, job):
    with sf.SoundFile(source) as f:
        if (
            f.format not in ("WAV", "WAVEX", "RF64")
            or f.subtype != "PCM_16"
            or not f.frames
        ):
            raise ValueError("Expected nonempty PCM16 WAV")
        state = {
            "source": str(source.resolve()),
            "sha256": digest(source),
            "rate": f.samplerate,
            "frames": f.frames,
            "channels": f.channels,
            "chunks": [],
        }
        for start in range(0, f.frames, 45 * f.samplerate):
            end = min(start + 45 * f.samplerate, f.frames)
            state["chunks"].append(
                {"start": start, "end": end, "reviewed": False, "notes": "", "cuts": []}
            )
    job.mkdir(parents=True, exist_ok=False)
    (job / "review.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def validate(state, f):
    pos = 0
    cuts = []
    for chunk in state["chunks"]:
        if (
            chunk["start"] != pos
            or chunk["end"] != min(pos + 45 * f.samplerate, f.frames)
            or pos >= f.frames
        ):
            raise ValueError("Coverage gap or overlap")
        if chunk.get("unresolved"):
            raise ValueError(f"Unresolved question at frame {pos}")
        if chunk["reviewed"] is not True or not chunk["notes"].strip():
            raise ValueError(f"Pending review at frame {pos}")
        for start, end, reason in chunk["cuts"]:
            if not (
                type(start) == type(end) == int
                and pos <= start < chunk["end"]
                and start < end <= f.frames
                and reason.strip()
            ):
                raise ValueError("Invalid cut")
            if cuts and start <= cuts[-1][1]:
                raise ValueError("Merge adjacent cuts and check order")
            cuts.append((start, end))
        pos = chunk["end"]
    if pos != f.frames or cuts == [(0, pos)]:
        raise ValueError("Incomplete coverage or empty output")
    if "sequence" in state:
        if cuts:
            raise ValueError("Use either sequence or cuts")
        spans = []
        for start, end, reason in state["sequence"]:
            if not (
                type(start) == type(end) == int
                and 0 <= start < end <= pos
                and reason.strip()
            ):
                raise ValueError("Invalid sequence")
            spans.append((start, end))
        if not spans:
            raise ValueError("Empty sequence")
        return spans
    return [
        (a, b)
        for a, b in zip([0] + [b for a, b in cuts], [a for a, b in cuts] + [pos])
        if a < b
    ]


def render(job, state):
    source = Path(state["source"])
    if digest(source) != state["sha256"]:
        raise ValueError("Source changed")
    with sf.SoundFile(source) as f:
        spans = validate(state, f)
        write_spans(job, f, spans)


def write_spans(job, f, spans):
    """Write a checked list of source ranges, with 3 ms fades at joins."""
    if not spans or any(not 0 <= a < b <= f.frames for a, b in spans):
        raise ValueError("Out-of-range audio")
    length = sum(b - a for a, b in spans)
    if length * f.channels * 2 >= 2**32 - 64:
        raise ValueError("Exceeds WAV size limit")
    fade = round(0.003 * f.samplerate)
    pos = written = 0
    joins = []
    with sf.SoundFile(
        job / "edit.wav", "x", f.samplerate, f.channels, subtype="PCM_16"
    ) as out:
        for i, (pos, stop) in enumerate(spans):
            if written:
                joins.append(written)
            f.seek(pos)
            while f.tell() < stop:
                offset = f.tell()
                x = f.read(min(480000, stop - offset), always_2d=True)
                if not len(x):
                    raise OSError("Unexpected EOF")
                if (i or pos) and offset == pos:
                    n = min(fade, len(x))
                    x[:n] *= np.linspace(0, 1, n)[:, None]
                if (stop < f.frames or i < len(spans) - 1) and stop - f.tell() < fade:
                    n = min(len(x), fade - (stop - f.tell()))
                    x[-n:] *= (np.arange(n)[::-1] + stop - f.tell())[:, None] / max(
                        1, fade - 1
                    )
                out.write(x)
                written += len(x)

    if written != length or sf.info(job / "edit.wav").frames != length:
        raise OSError("Length mismatch")
    (job / "joins.json").write_text(json.dumps(joins) + "\n", encoding="utf-8")


def clip(job, state, index):
    chunk = state["chunks"][index]
    with sf.SoundFile(state["source"]) as f:
        start = max(0, chunk["start"] - 5 * f.samplerate)
        end = min(f.frames, chunk["end"] + 5 * f.samplerate)
        f.seek(start)
        audio = f.read(end - start, always_2d=True)
        proxy = resample_poly(audio[:, 0], 16000, f.samplerate)
        sf.write(job / f"{index}.wav", proxy, 16000, subtype="PCM_16")
        packet = {"origin_frame": start, "rate": f.samplerate, "core": chunk}
        cues = job / "cues.json"
        if cues.exists():
            document = json.loads(cues.read_text(encoding="utf-8"))
            if document["source_sha256"] != state["sha256"]:
                raise ValueError("Listening cues belong to another source")
            packet["listening_cues"] = document["blocks"][index]
        context = job / "context.json"
        if context.exists():
            data = json.loads(context.read_text(encoding="utf-8"))
            if data["source_sha256"] != state["sha256"]:
                raise ValueError("Context belongs to another source")
            packet["context"] = {
                "candidates": data["candidates"],
                "names": data.get("names", []),
                "aliases": data["aliases"],
                "scenes": [
                    s
                    for s in data["scenes"]
                    if s["start"] < end / f.samplerate
                    and s["end"] > start / f.samplerate
                ],
            }
        print(json.dumps(packet, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True, dest="cmd")
    for cmd in ["init", "clip", "render", "status"]:
        p = sub.add_parser(cmd)
        p.add_argument("job", type=Path)
        if cmd == "init":
            p.add_argument("source", type=Path)
        if cmd == "clip":
            p.add_argument("index", type=int)
    args = parser.parse_args()
    if args.cmd == "init":
        init(args.source, args.job)
    else:
        state = json.loads((args.job / "review.json").read_text(encoding="utf-8"))
        if args.cmd == "clip":
            clip(args.job, state, args.index)
        elif args.cmd == "render":
            render(args.job, state)
        else:
            pending = [
                i
                for i, c in enumerate(state["chunks"])
                if not c["reviewed"] or not c["notes"].strip() or c.get("unresolved")
            ]
            print(
                {
                    "total": len(state["chunks"]),
                    "pending": len(pending),
                    "next_indices": pending[:10],
                }
            )
