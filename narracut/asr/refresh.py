"""Refresh the transcript of a revised raw-only master using verified PCM matches."""

import argparse
import json
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.asr.backend import name as backend_name
from narracut.asr.backend import same_encoder
from narracut.asr.literal import (
    export,
    load_model,
    needs_retry,
    refine,
    transcribe_part,
)
from narracut.audio.edit_map import unchanged_pcm
from narracut.review.listen import save


def shifted(part, delta):
    result = {**part, "start": part["start"] + delta, "end": part["end"] + delta}
    result["words"] = [
        {**w, "start": w["start"] + delta, "end": w["end"] + delta}
        for w in part["words"]
    ]
    if "retry_boundaries" in part:
        result["retry_boundaries"] = [x + delta for x in part["retry_boundaries"]]
    return result


def run(parent, job, transcript, model, out):
    old = json.loads(transcript.read_text(encoding="utf-8"))
    settings = old["settings"]
    source = job / "voice.wav"
    if (
        digest(parent / "voice.wav") != settings["source_sha256"]
        or not same_encoder({"backend": settings["backend"]}, {"backend": backend_name()})
        or settings["language"] != "es"
        or settings["mode"] != "verbatim"
    ):
        raise ValueError("Previous model or master mismatch")
    for name, sha in settings["files"].items():
        if (
            not (model / name).resolve().is_relative_to(model.resolve())
            or digest(model / name) != sha
        ):
            raise ValueError("Model mismatch")
    config = {
        **settings,
        "source_sha256": digest(source),
        "previous_transcript": digest(transcript),
    }
    parts = []
    net = None
    with sf.SoundFile(parent / "voice.wav") as f, sf.SoundFile(source) as g:
        offset = unchanged_pcm(parent, job, f, g)
        pos = 0
        reused = 0

        def fill(a, b):
            nonlocal net
            if b == a:
                return
            if net is None:
                net = load_model(model)
            n = (b - a + 23 * g.samplerate - 1) // (23 * g.samplerate)
            for i in range(n):
                x = a + (b - a) * i // n
                y = a + (b - a) * (i + 1) // n
                parts.append(refine(net, g, transcribe_part(net, g, x, y)))

        for part in old["parts"]:
            a, b = part["start"], part["end"]
            delta = offset(a, b)
            if delta is None or a + delta < pos or needs_retry(part):
                continue
            fill(pos, a + delta)
            parts.append(shifted(part, delta))
            reused += 1
            pos = b + delta
        fill(pos, g.frames)
        if digest(source) != config["source_sha256"]:
            raise ValueError("Master changed")
        out.mkdir(parents=True)
        save(out / "settings.json", config)
        save(
            out / "transcript.json",
            {
                "source": str(source.resolve()),
                "frames": g.frames,
                "rate": g.samplerate,
                "settings": config,
                "parts": parts,
            },
        )
        export(out, parts, g.samplerate)
        print(
            len(parts),
            "windows,",
            reused,
            "PCM matches,",
            sum(len(p["words"]) for p in parts),
            "timed words",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("parent", "job", "transcript", "model", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
