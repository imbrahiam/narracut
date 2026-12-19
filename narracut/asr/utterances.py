"""Decode pause-separated speech independently so the model cannot collapse takes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.literal import audio16, load_model
from narracut.review.listen import save
from narracut.studio import activity


def levels(f):
    step = f.samplerate // 200
    f.seek(0)
    db = []
    for x in f.blocks(step * 6000, dtype="float32", always_2d=True):
        y = x[: len(x) // step * step].reshape(-1, step, f.channels)
        db.append(np.mean(y * y, axis=1).max(1))
    return 10 * np.log10(np.concatenate(db) + 1e-12)


def segments(db):
    quiet = db < -36
    gaps = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    gaps = gaps[np.diff(gaps).ravel() >= 36]
    for a, b in zip(np.r_[0, gaps[:, 1]], np.r_[gaps[:, 0], len(db)]):
        if b - a >= 7:
            yield int(a), int(b)


def validate_timing(part, frames):
    prev = max(0, (part["a"] - 17) * 240)
    for a, b, _ in part["words"]:
        if not prev <= a < b <= min(frames, (part["b"] + 20) * 240):
            raise ValueError(
                "Invalid or overlapping ASR timestamps. Re-align the utterance before editing."
            )
        prev = b


@activity.track("utterances")
def run(source, model, out):
    out.mkdir(exist_ok=True, parents=True)
    config = {
        "source_sha256": digest(source),
        "weights": digest(model / "model.safetensors"),
        "version": 1,
    }
    path = out / "settings.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("Source or model mismatch")
    save(path, config)
    net = None
    records = []
    start = time.monotonic()
    with sf.SoundFile(source) as f:
        if f.samplerate != 48000 or f.channels not in (1, 2):
            raise ValueError("Expected 48 kHz voice")
        db = levels(f)
        spans = list(segments(db))
        for i, (a, b) in enumerate(spans):
            record = out / f"{i:05}.json"
            if record.exists():
                part = json.loads(record.read_text(encoding="utf-8"))
                if (part["a"], part["b"]) != (a, b):
                    raise ValueError("Wrong cached region")
            else:
                left = max(0, a - 17) * 240
                end = min(f.frames, (b + 20) * 240)
                tokens = []
                text = ""
                if b - a >= 21:
                    if net is None:
                        net = load_model(model)
                    signal = audio16(f, left, end)
                    result = net.generate(
                        signal,
                        language="es",
                        transcript_mode="verbatim",
                        word_timestamps=True,
                        max_tokens=max(12, int(14 * len(signal) / 16000)),
                    )
                    text = result.text.strip()
                    for s in result.segments:
                        for w in s.get("words", []):
                            tokens.append(
                                [
                                    left + round(w["start"] * 48000),
                                    min(end, left + round(w["end"] * 48000)),
                                    w["word"],
                                ]
                            )
                part = {"a": a, "b": b, "text": text, "words": tokens}
            validate_timing(part, f.frames)
            if not record.exists():
                save(record, part)
            records.append(part)
            activity.progress(i + 1, len(spans))
            if i % 100 == 0:
                print(
                    i,
                    len(spans),
                    round(time.monotonic() - start, 2),
                    part["text"][:80],
                    flush=True,
                )
        if digest(source) != config["source_sha256"]:
            raise ValueError("Recording changed")
        save(out / "utterances.json", {**config, "frames": f.frames, "parts": records})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "model", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
