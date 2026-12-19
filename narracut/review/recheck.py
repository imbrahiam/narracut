"""Re-listen to short spots without appending audio to the prior request."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.review.listen import QA, RAW, RequestBudget, review, save


def check(report, workers, max_requests=None):
    budget = RequestBudget(max_requests)
    data = json.loads(report.read_text(encoding="utf-8"))
    src = Path(data["source"])
    if digest(src) != data["sha256"]:
        raise ValueError("Source changed")
    info = sf.info(src)
    rate = info.samplerate
    directory = report.parent / "spots"
    directory.mkdir(exist_ok=True)
    prompt = RAW if data["mode"] == "raw" else QA
    todo = set()
    for row in data["parts"]:
        if row["end"] - row["origin"] >= 30 * rate:
            todo.add((row["block"], row["origin"] + 30 * rate))
        elif data["mode"] == "qa":
            for t, _, _ in row["result"]["eventos"]:
                todo.add(
                    (
                        row["block"],
                        min(info.frames - 1, row["origin"] + round(t * rate)),
                    )
                )

    def run(item):
        i, c = item
        return review(
            src,
            directory,
            prompt,
            info,
            i,
            max(0, c - rate * 3),
            min(info.frames, c + rate * 3),
            budget,
        )

    with ThreadPoolExecutor(workers) as pool:
        parts = [p for group in pool.map(run, sorted(todo)) for p in group]
    save(
        directory / "report.json",
        {"sha256": data["sha256"], "mode": data["mode"], "parts": parts},
    )
    print(len(parts), "spot checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--max-requests", type=int)
    check(**vars(p.parse_args()))
