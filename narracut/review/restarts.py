"""Flag repeated phrases in the rendered Spanish voice for listening, never cut them."""

import argparse
import csv
from difflib import SequenceMatcher
from pathlib import Path

from narracut.audio.raw_edit import norm


def repeats(rows, rate=48000):
    tokens = [norm(row["word"]) for row in rows]
    resume = 0
    for i, first in enumerate(tokens):
        if i < resume or not first:
            continue
        best = None
        for j in range(i + 1, min(i + 13, len(rows))):
            if tokens[j] != first:
                continue
            if int(rows[j]["start_frame"]) - int(rows[i]["start_frame"]) > rate * 6:
                break
            for n in range(min(j - i, len(rows) - j), 0, -1):
                left = "".join(tokens[i : i + n])
                right = "".join(tokens[j : j + n])
                if len(left) < 2 or n == 1 and j > i + 1:
                    continue
                if left == right:
                    ratio = 1.0
                elif n >= 2 and len(left) >= 8:
                    ratio = SequenceMatcher(None, left, right, autojunk=False).ratio()
                    if ratio < 0.8:
                        continue
                else:
                    continue
                weight = (n * ratio, j == i + n, -j)
                if best is None or weight > best[0]:
                    best = (weight, j, n, ratio)
                break
        if best is not None:
            _, j, n, ratio = best
            resume = j + n
            yield {
                "start_frame": int(rows[i]["start_frame"]),
                "restart_frame": int(rows[j]["start_frame"]),
                "end_frame": int(rows[j + n - 1]["end_frame"]),
                "similarity": round(ratio, 3),
                "context": " ".join(r["word"] for r in rows[max(i - 4, 0) : j + n + 4]),
            }


def run(words, output):
    with words.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "start_frame",
                "restart_frame",
                "end_frame",
                "similarity",
                "context",
            ],
        )
        writer.writeheader()
        writer.writerows(repeats(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("words", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
