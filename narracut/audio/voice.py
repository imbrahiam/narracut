"""A conservative gain-only pass for already compressed stereo narration."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import soundfile as sf

from narracut import digest


def measure(src):
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(src),
        "-vn",
        "-af",
        "loudnorm=I=-18:TP=-2:LRA=7:print_format=json",
        "-f",
        "null",
        "-",
    ]
    log = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    stats = json.loads(re.findall(r'\{[^{}]*"input_i"[^{}]*\}', log)[-1])
    return {k: float(stats["input_" + k]) for k in ("i", "tp", "lra")}


def level(src, out, target=-18, ceiling=-2):
    import math

    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    before = measure(src)
    if not all(map(math.isfinite, before.values())):
        raise ValueError("Cannot measure input")
    gain = min(target - before["i"], ceiling - 0.2 - before["tp"])
    subprocess.run(
        [
            "ffmpeg",
            "-n",
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-af",
            f"volume={gain}dB",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s24le",
            "-rf64",
            "auto",
            str(out),
        ],
        check=True,
    )
    after = measure(out)
    info = sf.info(out)
    if after["tp"] > ceiling or not all(map(math.isfinite, after.values())):
        raise ValueError("Peak or measurement failure")
    report = {
        "source": str(src),
        "source_sha256": digest(src),
        "output_sha256": digest(out),
        "before": before,
        "gain_db": round(gain, 3),
        "after": after,
        "target_lufs": target,
        "ceiling_dbtp": ceiling,
        "within_target": abs(after["i"] - target) <= 0.3,
        "frames": info.frames,
        "rate": info.samplerate,
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    level(**vars(p.parse_args()))
