"""Level a 48 kHz voice edit with optional gentle stereo-linked compression."""

import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from narracut import digest


def measure(src):
    """EBU R128 input measurement, without running dynamic normalization."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-i",
        str(src),
        "-vn",
        "-af",
        "ebur128=peak=true:framelog=verbose",
        "-f",
        "null",
        "-",
    ]
    log = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    summary = log.rsplit("Summary:", 1)[-1]
    values = {}
    for key, label in [("i", "I"), ("tp", "Peak"), ("lra", "LRA")]:
        match = re.search(r"^\s*" + label + r":\s+(\S+)", summary, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing EBU measurement: {label}")
        values[key] = float(match.group(1))
    if not all(map(math.isfinite, values.values())) or values["i"] <= -70:
        raise ValueError("Cannot measure narration")
    return values


def process(src, out, compress=True, target=-18, peak=-2):
    info = sf.info(src)
    if info.samplerate != 48000 or info.channels not in (1, 2):
        raise ValueError("Expected mono or stereo 48 kHz")
    if (
        out.suffix.lower() != ".wav"
        or out.exists()
        or out.with_suffix(".json").exists()
    ):
        raise ValueError("Use a new WAV path")
    before = measure(src)
    apply = compress and before["i"] < -15
    chain = (
        "acompressor=threshold=0.1:ratio=2.3:attack=6:release=105:knee=2.5:link=maximum:detection=rms"
        if apply
        else "anull"
    )

    def run(source, file, filters, codec):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-i",
                str(source),
                "-af",
                filters,
                "-c:a",
                codec,
                "-rf64",
                "auto",
                str(file),
            ],
            check=True,
        )
        if sf.info(file).frames != info.frames:
            raise ValueError("Frame count changed")

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        audio = Path(tmp) / "voice.wav"
        run(src, audio, chain, "pcm_f32le")
        gain = target - measure(audio)["i"]
        for attempt in range(3):
            dest = Path(tmp) / f"{attempt}.wav"
            limit = 10 ** ((peak - 0.7) / 20)
            filters = f"volume={gain}dB,alimiter=limit={limit}:attack=5:release=90:level=false:latency=true"
            run(audio, dest, filters, "pcm_s24le")
            after = measure(dest)
            if after["tp"] > peak:
                raise ValueError("True peak above ceiling")
            if abs(after["i"] - target) <= 0.2:
                break
            gain += target - after["i"]
        else:
            raise ValueError("Integrated loudness outside tolerance")
        report = {
            "source_sha256": digest(src),
            "sha256": digest(dest),
            "frames": info.frames,
            "meter": "FFmpeg ebur128, true peak",
            "before": before,
            "after": after,
            "compressor": chain,
            "post": filters,
            "target_lufs": target,
            "ceiling_dbtp": peak,
        }
        dest.rename(out)
        out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--no-compression", action="store_true")
    args = p.parse_args()
    print(process(args.source, args.out, not args.no_compression))
