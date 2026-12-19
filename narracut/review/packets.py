"""Prepare local listening clips without sending audio or changing review state."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.review.listen import proxy, save


def prepare(source, out, seconds=23):
    if not 1 <= seconds <= 23:
        raise ValueError("Expected 1–23 s")
    sha = digest(source)
    directory = out / sha / f"mp3-vbr16-v2-{seconds}"
    directory.mkdir(parents=True, exist_ok=True)
    info = sf.info(source)
    rate = info.samplerate
    manifest = directory / "packets.json"
    saved = {}
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data["sha256"] != sha:
            raise ValueError("Source mismatch")
        saved = {p["start"]: p for p in data["parts"]}

    def one(item):
        block, start, stop = item
        pad = min(2 * rate, (stop - start) // 4)
        a, b = max(0, start - pad), min(info.frames, stop + pad)
        path = directory / f"{block:04}-{start}-{stop}.mp3"
        coords = {
            "block": block,
            "start": start,
            "stop": stop,
            "origin": a,
            "end": b,
            "file": path.name,
        }
        cached = saved.get(start)
        if (
            cached
            and all(cached[k] == v for k, v in coords.items())
            and path.is_file()
            and digest(path) == cached["audio_sha256"]
        ):
            return cached
        audio = proxy(source, a, b, rate)
        decoded = sf.info(io.BytesIO(audio))
        if (
            decoded.channels != 1
            or decoded.samplerate != 16000
            or abs(decoded.frames - (b - a) * 16000 / rate) > 1
        ):
            raise ValueError(f"Proxy duration mismatch at {start}")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            f.write(audio)
        os.replace(f.name, path)
        return {
            **coords,
            "bytes": len(audio),
            "audio_sha256": hashlib.sha256(audio).hexdigest(),
        }

    tasks = []
    for i, a in enumerate(range(0, info.frames, 45 * rate)):
        end = min(info.frames, a + 45 * rate)
        tasks.extend(
            (i, t, min(end, t + seconds * rate)) for t in range(a, end, seconds * rate)
        )
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(one, tasks))
    if digest(source) != sha:
        raise ValueError("Source changed")
    report = {
        "source": str(source.resolve()),
        "sha256": sha,
        "rate": rate,
        "frames": info.frames,
        "bytes": sum(p["bytes"] for p in parts),
        "parts": parts,
    }
    save(manifest, report)
    print(manifest, len(parts), report["bytes"], "bytes")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=int, default=23)
    prepare(**vars(p.parse_args()))
