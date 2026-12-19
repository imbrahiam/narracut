"""Build a resumable local ASR index. Never marks audio as reviewed."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

from narracut import digest
from narracut.studio import activity


@activity.track("whisper", "job")
def transcribe(job, model, full=False):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    if digest(Path(state["source"])) != state["sha256"]:
        raise ValueError("Source changed")
    rate = state["rate"]
    directory = job / "asr-v2" / state["sha256"] / digest(model)
    directory.mkdir(parents=True, exist_ok=True)
    count = len(state["chunks"])
    selected = (
        range(count)
        if full
        else sorted(
            {*range(min(8, count)), count // 2, *range(max(0, count - 4), count)}
        )
    )
    with sf.SoundFile(state["source"]) as f, tempfile.TemporaryDirectory() as tmp:
        proxy = Path(tmp) / "clip.wav"
        for n, i in enumerate(selected):
            activity.progress(n, len(selected))
            dest = directory / f"{i:04}.json"
            if dest.exists():
                continue
            chunk = state["chunks"][i]
            origin = max(0, chunk["start"] - rate * 5)
            f.seek(origin)
            y = f.read(min(f.frames, chunk["end"] + rate * 5) - origin, always_2d=True)
            sf.write(proxy, resample_poly(y[:, 0], 16000, rate), 16000)
            subprocess.run(
                [
                    "whisper-cli",
                    "-m",
                    str(model),
                    "-l",
                    "es",
                    "-ojf",
                    "-np",
                    "-bs",
                    "1",
                    "-bo",
                    "1",
                    "-f",
                    str(proxy),
                    "-of",
                    str(proxy),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            segments = json.loads(Path(str(proxy) + ".json").read_text(encoding="utf-8"))[
                "transcription"
            ]
            rows = []
            for s in segments:
                a, b = [
                    round(origin / rate + s["offsets"][k] / 1000, 3)
                    for k in ["from", "to"]
                ]
                if a < chunk["end"] / rate and b > chunk["start"] / rate:
                    rows.append({"start": a, "end": b, "text": s["text"].strip()})
            tmpfile = dest.with_suffix(".tmp")
            tmpfile.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            tmpfile.replace(dest)
            print(i, len(rows), flush=True)
    print(directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--model", type=Path, default=Path("work/models/small.bin"))
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    transcribe(args.job, args.model, args.full)
