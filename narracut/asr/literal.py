"""Local, timestamped Spanish transcription. No remote audio or edit approval."""

import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from narracut.studio import activity


def audio16(f, start, end):
    if not 0 <= start < end <= f.frames:
        raise ValueError("Invalid audio window")
    f.seek(start)
    data = f.read(end - start, always_2d=True, dtype="float32")
    if len(data) != end - start or not np.isfinite(data).all():
        raise ValueError("Invalid audio")
    mono = data.mean(axis=1)
    if mono.std() < 0.15 * data.std():
        mono = data[:, data.std(axis=0).argmax()]
    return resample_poly(mono, 16000, f.samplerate)


def load_model(path: Path):
    if not (path / "model.safetensors").is_file():
        raise ValueError("Install local model first")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_audio.stt import load

    # Bound reusable GPU allocations on machines with shared memory.
    mx.set_cache_limit(256 * 1024**2)
    return load(str(path.resolve()))


def windows(f, seconds=23):
    """Partition on the quietest 100 ms in the final 4 s before each limit."""
    rate = f.samplerate
    step = rate // 100
    if not 6 <= seconds <= 30 or rate % 100:
        raise ValueError("Use 6–30 s and a sample rate divisible by 100")
    pos = 0
    while pos < f.frames:
        end = min(pos + seconds * rate, f.frames)
        if end < f.frames:
            # Avoid a short final fragment.
            end = min(end, f.frames - 3 * rate)
            begin = max(pos + 2 * rate, end - 4 * rate)
            f.seek(begin)
            x = f.read(end - begin, dtype="float32", always_2d=True)
            x = x[: len(x) // step * step].reshape(-1, step, f.channels)
            power = np.mean(x * x, axis=1).max(axis=1)
            energy = np.convolve(power, np.ones(10), mode="valid")
            end = begin + (int(np.argmin(energy)) + 5) * step
        yield pos, end
        pos = end


def transcribe_part(net, f, a, b):
    result = net.generate(
        audio16(f, a, b),
        language="es",
        transcript_mode="verbatim",
        word_timestamps=True,
    )
    words = []
    missed = list(result.unaligned_words or [])
    for segment in result.segments:
        for token in segment.get("words", []):
            start = a + round(token["start"] * f.samplerate)
            stop = min(b, a + round(token["end"] * f.samplerate))
            if not a <= start < stop <= b or (words and start < words[-1]["end"]):
                missed.append({"word": token["word"], "reason": "invalid timing"})
                continue
            words.append({"text": token["word"], "start": start, "end": stop})
    return {
        "start": a,
        "end": b,
        "text": result.text,
        "words": words,
        "unaligned": missed,
        "alignment_error": result.alignment_error,
    }


def needs_retry(part):
    return bool(
        part["alignment_error"]
        or part["unaligned"]
        or re.search(r"(.)\1{7,}", part["text"])
        or "".join(part["text"].split()) != "".join(w["text"] for w in part["words"])
    )


def refine(net, f, part, depth=2):
    """Retry a failed alignment at a quiet interior boundary, preserving both sides."""
    a, b = part["start"], part["end"]
    if depth == 0 or not needs_retry(part) or b - a < 6 * f.samplerate:
        return part
    step = f.samplerate // 100
    middle = (a + b) // 2
    left = middle - f.samplerate
    f.seek(left)
    x = f.read(2 * f.samplerate, always_2d=True, dtype="float32")
    power = np.mean(x.reshape(-1, step, f.channels) ** 2, axis=1).max(axis=1)
    split = (
        left + (int(np.argmin(np.convolve(power, np.ones(8), mode="valid"))) + 4) * step
    )
    pieces = [
        refine(net, f, transcribe_part(net, f, x, y), depth - 1)
        for x, y in ((a, split), (split, b))
    ]
    if any(needs_retry(p) or not p["words"] for p in pieces):
        return part
    return {
        "start": a,
        "end": b,
        "text": " ".join(p["text"].strip() for p in pieces),
        "words": pieces[0]["words"] + pieces[1]["words"],
        "unaligned": [],
        "alignment_error": None,
        "retry_boundaries": [
            *pieces[0].get("retry_boundaries", []),
            split,
            *pieces[1].get("retry_boundaries", []),
        ],
    }


def subtitles(part, rate):
    """Keep each cue on word boundaries, with the full window as a flagged fallback."""
    tokens = part["words"]
    if (
        part["unaligned"]
        or part["alignment_error"]
        or "".join(part["text"].split()) != "".join(w["text"] for w in tokens)
    ):
        if part["text"].strip():
            yield {
                "start": part["start"],
                "end": part["end"],
                "text": part["text"],
                "approximate": True,
            }
        return
    group = []
    for w in tokens:
        if group and (
            w["start"] - group[-1]["end"] >= 0.55 * rate
            or w["end"] - group[0]["start"] > 5 * rate
            or sum(len(t["text"]) + 1 for t in group) + len(w["text"]) > 74
            or group[-1]["text"].endswith((".", "?", "!"))
        ):
            yield cue(group)
            group = []
        group.append(w)
    if group:
        yield cue(group)


def cue(group):
    return {
        "start": group[0]["start"],
        "end": group[-1]["end"],
        "text": " ".join(w["text"] for w in group),
        "words": group,
    }


def stamp(frames, rate):
    seconds, ms = divmod(round(frames * 1000 / rate), 1000)
    minutes, s = divmod(seconds, 60)
    hours, m = divmod(minutes, 60)
    return f"{hours:02}:{m:02}:{s:02},{ms:03}"


def export(folder, parts, rate, job=None):
    import csv
    import io

    from narracut import digest
    from narracut.review.listen import save

    text, srt, warnings = [], [], []
    csv_data = io.StringIO()
    writer = csv.writer(csv_data)
    writer.writerow(["start_s", "end_s", "start_frame", "end_frame", "word"])
    number = 0
    if job:
        state = json.loads((job / "review.json").read_text())
        config = json.loads((folder / "settings.json").read_text())
        if (
            state["sha256"] != config["source_sha256"]
            or state["rate"] != rate
            or state["frames"] != parts[-1]["end"]
        ):
            raise ValueError("Source does not match job")
        index = job / "asr-v2" / state["sha256"] / digest(folder / "settings.json")
        rows = [[] for _ in state["chunks"]]
    for part in parts:
        text.append(part["text"])
        for word in part["words"]:
            a, b = word["start"], word["end"]
            writer.writerow([f"{a / rate:.6f}", f"{b / rate:.6f}", a, b, word["text"]])
        if not part["text"].strip() or part["unaligned"] or part["alignment_error"]:
            warnings.append(
                {
                    "start_s": part["start"] / rate,
                    "reason": part["alignment_error"]
                    or ("empty" if not part["text"].strip() else "unaligned"),
                }
            )
        for c in subtitles(part, rate):
            number += 1
            a, b = c["start"], c["end"]
            srt.append(
                f"{number}\n{stamp(a, rate)} --> {stamp(b, rate)}\n{c['text']}\n\n"
            )
            if c.get("approximate") and not (
                part["unaligned"] or part["alignment_error"]
            ):
                warnings.append({"start_s": a / rate, "reason": "text mismatch"})
            if job:
                row = {"start": a / rate, "end": b / rate, "text": c["text"]}
                if "words" in c:
                    row["timed"] = [[w["text"], w["start"] / rate] for w in c["words"]]
                rows[a // (45 * rate)].append(row)
    for filename, data in [
        ("transcript.txt", "\n".join(text) + "\n"),
        ("transcript.srt", "".join(srt)),
        ("words.csv", csv_data.getvalue()),
    ]:
        path = folder / filename
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(data)
        temp.replace(path)
    save(folder / "warnings.json", warnings)
    if job:
        index.mkdir(parents=True, exist_ok=True)
        for i, block in enumerate(rows):
            save(index / f"{i:04}.json", block)
    print(number, "subtitles,", len(warnings), "windows to check")


@activity.track("literal")
def run(source, model, out, seconds=23, job=None):
    import time
    from hashlib import sha256
    from importlib.metadata import version

    import soundfile as sf

    from narracut import digest
    from narracut.review.listen import save

    began = time.monotonic()
    audio_hash = digest(source)
    weights = {
        p.relative_to(model).as_posix(): digest(p)
        for p in sorted(model.rglob("*"))
        if p.name.endswith((".json", ".safetensors"))
    }
    if "model.safetensors" not in weights:
        raise ValueError("Missing weights")
    config = {
        "source_sha256": audio_hash,
        "files": weights,
        "backend": version("mlx-audio"),
        "language": "es",
        "mode": "verbatim",
        "seconds": seconds,
        "algorithm": 1,
    }
    key = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    folder = out / key
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "settings.json", config)
    parts = []
    net = None
    with sf.SoundFile(source) as f:
        rate = f.samplerate
        frames = f.frames
        print(folder, flush=True)
        for i, (a, b) in enumerate(windows(f, seconds)):
            dest = folder / f"{i:05}.json"
            if dest.exists():
                part = json.loads(dest.read_text())
                if (part["start"], part["end"]) != (a, b):
                    raise ValueError("Wrong cached window")
            else:
                if net is None:
                    net = load_model(model)
                part = transcribe_part(net, f, a, b)
                save(dest, part)
            if needs_retry(part) and "retry_attempted" not in part:
                if net is None:
                    net = load_model(model)
                part = refine(net, f, part)
                part["retry_attempted"] = True
                save(dest, part)
            parts.append(part)
            activity.progress(b, frames)
            if i % 10 == 0:
                print(
                    i,
                    round(b / rate, 2),
                    round(time.monotonic() - began, 2),
                    part["text"][:75],
                    flush=True,
                )
    if digest(source) != audio_hash:
        raise ValueError("Source changed during transcription")
    save(
        folder / "transcript.json",
        {
            "source": str(source.resolve()),
            "rate": rate,
            "frames": frames,
            "settings": config,
            "parts": parts,
        },
    )
    export(folder, parts, rate, job)
    print(
        "Done",
        folder,
        len(parts),
        sum(len(p["words"]) for p in parts),
        "timed words",
        sum(len(p["unaligned"]) for p in parts),
        "unaligned",
        time.monotonic() - began,
        flush=True,
    )
    return folder


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    for name in ("source", "model", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seconds", type=int, default=23)
    p.add_argument("--job", type=Path, help="Also index a matching NarraCut job")
    run(**vars(p.parse_args()))
