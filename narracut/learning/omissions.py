"""Find speech that may have been skipped by word alignment. Listening cues only."""

import argparse
import csv
import json
from pathlib import Path

from narracut import digest


def suspicious_intervals(part, minimum=0.34):
    """Include leading and trailing gaps, internal gaps and stretched short words."""
    left, right = part["a"] * 240, part["b"] * 240
    prev = left
    for start, stop, text in part["words"]:
        end = min(right, start)
        if end - prev >= minimum * 48000:
            yield prev, end, "gap"
        a, b = max(left, start), min(right, stop)
        if len(text) < 9 and b - a >= 0.85 * 48000:
            yield a, b, "stretched"
        prev = max(prev, stop)
    if right - prev >= minimum * 48000:
        yield prev, right, "gap" if part["words"] else "unaligned"


def report(utterances, output):
    spec = json.loads(utterances.read_text(encoding="utf-8"))
    sha = digest(utterances)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "source_sha256",
                "utterances_sha256",
                "unit",
                "start_frame",
                "stop_frame",
                "start_s",
                "stop_s",
                "reason",
                "context",
            ]
        )
        for i, part in enumerate(spec["parts"]):
            for a, b, reason in suspicious_intervals(part):
                writer.writerow(
                    [
                        spec["source_sha256"],
                        sha,
                        i,
                        a,
                        b,
                        a / 48000,
                        b / 48000,
                        reason,
                        part["text"],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("utterances", type=Path)
    p.add_argument("output", type=Path)
    report(**vars(p.parse_args()))
