"""Look for possible omissions in a local verbatim transcript. Never change it."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.literal import load_model, stamp, transcribe_part
from narracut.review.listen import save


def gaps(f, part):
    """Return gaps containing at least 240 ms above -38 dBFS away from edges."""
    rate = f.samplerate
    step = rate // 50
    left = part["start"]
    for token in [*part["words"], {"start": part["end"], "end": part["end"]}]:
        right = token["start"]
        if right - left >= 0.42 * rate:
            f.seek(left + rate // 20)
            count = (right - left - rate // 10) // step
            samples = f.read(count * step, dtype="float32", always_2d=True)
            power = np.mean(samples.reshape(count, step, f.channels) ** 2, axis=1)
            active = np.count_nonzero(power.max(axis=1) > 10 ** (-3.8))
            if active >= 12:
                yield left, right
        left = token["end"]


def regions(f, parts):
    """Merge nearby gaps, allowing context and keeping each retry short."""
    rate = f.samplerate
    pending = None
    for part in parts:
        for a, b in gaps(f, part):
            if pending and a - pending[1] < rate and b - pending[0] < 16 * rate:
                pending = pending[0], b
            else:
                if pending:
                    yield pending
                pending = a, b
    if pending:
        yield pending


def run(transcript, model, tight=False):
    data = json.loads(transcript.read_text(encoding="utf-8"))
    source = Path(data["source"])
    if digest(source) != data["settings"]["source_sha256"]:
        raise ValueError("Wrong audio")
    weights = digest(model / "model.safetensors")
    folder = transcript.parent / ("gaps-v1-" + weights[:12])
    folder.mkdir(exist_ok=True)
    checks = []
    net = None
    with sf.SoundFile(source) as f:
        r = f.samplerate
        for start, end in regions(f, data["parts"]):
            a = max(0, start - round(0.35 * r))
            b = min(f.frames, end + 2 * r)
            dest = folder / f"{a}-{b}.json"
            if dest.exists():
                retry = json.loads(dest.read_text(encoding="utf-8"))
            else:
                if net is None:
                    net = load_model(model)
                retry = transcribe_part(net, f, a, b)
                save(dest, retry)
            # If speech is still unaccounted for, try less right-hand context.
            short = None
            if tight and any(
                min(y, end) - max(x, start) > 0.35 * r for x, y in gaps(f, retry)
            ):
                stop = min(f.frames, end + round(0.35 * r))
                path = folder / f"{a}-{stop}.json"
                if path.exists():
                    short = json.loads(path.read_text(encoding="utf-8"))
                else:
                    if net is None:
                        net = load_model(model)
                    short = transcribe_part(net, f, a, stop)
                    save(path, short)
            previous = " ".join(
                w["text"]
                for p in data["parts"]
                if p["start"] < b and p["end"] > a
                for w in p["words"]
                if a <= (w["start"] + w["end"]) / 2 < b
            )
            checks.append(
                {
                    "time": stamp(start, r),
                    "gap_start_s": start / r,
                    "gap_end_s": end / r,
                    "original": previous,
                    "retry": retry["text"],
                    "file": dest.name,
                    **(
                        {"short": short["text"], "short_file": path.name}
                        if short
                        else {}
                    ),
                }
            )
    report = "checks-tight.json" if tight else "checks.json"
    save(
        folder / report,
        {"settings": data["settings"], "retry_weights": weights, "checks": checks},
    )
    print(folder / report, len(checks), "possible omissions")
    return folder / report


def compare(nano, full, output):
    a, b = [json.loads(path.read_text(encoding="utf-8")) for path in (nano, full)]
    if a["settings"] != b["settings"]:
        raise ValueError("Different transcripts")
    rows = []
    for x, y in zip(a["checks"], b["checks"], strict=True):
        if x["file"] != y["file"] or x["original"] != y["original"]:
            raise ValueError("Different audio windows")
        rows.append(
            [
                x["time"],
                x["gap_start_s"],
                x["gap_end_s"],
                x["original"],
                x["retry"],
                y["retry"],
                x.get("short", ""),
            ]
        )
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Tiempo",
                "Desde (s)",
                "Hasta (s)",
                "Texto inicial",
                "Nano",
                "Cohere 2B",
                "Nano breve",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("transcript", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--tight",
        action="store_true",
        help="Retry persistent gaps using shorter context",
    )
    p.add_argument(
        "--compare", type=Path, help="Compare this 2B run to Nano checks-tight.json"
    )
    args = p.parse_args()
    if args.compare and args.tight:
        p.error("Run --tight on Nano, then --compare on 2B")
    report = run(args.transcript, args.model, args.tight)
    if args.compare:
        compare(args.compare, report, args.transcript.parent / "review-gaps.csv")
