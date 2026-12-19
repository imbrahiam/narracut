"""Local listening cues. Never mutate an edit or treat ASR offsets as cuts."""

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.context import read_index
from narracut.review.acoustic import scan_audio


def words(text):
    return re.findall(
        "[a-z0-9]+",
        unicodedata.normalize("NFKD", text.casefold())
        .encode("ascii", "ignore")
        .decode(),
    )


def repeated(segments):
    # Do not join two ASR windows across their shared 5 s edges.
    blocks = defaultdict(list)
    for row in segments:
        blocks[row["block"]].append(row)
    seen = defaultdict(list)
    for block, rows in sorted(blocks.items()):
        tokens = []
        for r in rows:
            if "timed" in r:
                tokens.extend((w, t) for raw, t in r["timed"] for w in words(raw))
                continue
            phrase = words(r["text"])
            step = (r["end"] - r["start"]) / max(1, len(phrase))
            tokens.extend((w, r["start"] + i * step) for i, w in enumerate(phrase))
        for i in range(len(tokens) - 2):
            for n in (3, 6):
                seq = tokens[i : i + n]
                if len(seq) < n or seq[-1][1] - seq[0][1] > 6:
                    continue
                key = tuple(w for w, t in seq)
                if len(set(key)) < 2:
                    continue
                start = seq[0][1]
                history = seen[key]
                for prev, other_block, other_i in reversed(history):
                    gap = start - prev
                    if gap > 300:
                        break
                    if other_block != block and abs(gap) < 10:
                        continue
                    if gap < 0.45 or (other_block == block and i - other_i < n):
                        continue
                    if n == 3 and gap > 12:
                        break
                    yield (prev, start, " ".join(key))
                    break
                history.append((start, block, i))


def group(rows):
    candidates = []
    for a, b, text in sorted(repeated(rows)):
        if (
            candidates
            and a - candidates[-1]["first_s"] < 2.5
            and abs(b - candidates[-1]["second_s"]) < 2.5
        ):
            if len(text) > len(candidates[-1]["phrase"]):
                candidates[-1]["phrase"] = text
            continue
        candidates.append(
            {"first_s": round(a, 2), "second_s": round(b, 2), "phrase": text}
        )
    return candidates


def pauses(path):
    db = []
    with sf.SoundFile(path) as f:
        if f.samplerate % 100:
            raise ValueError("Expected whole 10 ms frames")
        w = f.samplerate // 100
        for x in f.blocks(w * 2000, dtype="float32", always_2d=True):
            x = x[: len(x) // w * w].reshape(-1, w, f.channels)
            db.append(10 * np.log10(np.mean(x * x, axis=1).max(axis=1) + 1e-12))
    quiet = np.concatenate(db) < -42
    return [
        [a / 100, b / 100]
        for a, b in np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
        if b - a >= 30
    ]


def scan(job, model=None):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    if digest(Path(state["source"])) != state["sha256"]:
        raise ValueError("Source changed")
    count = len(state["chunks"])
    cues = [{"repeats": [], "acoustic": [], "quiet_s": []} for _ in range(count)]
    reps = []
    if model:
        _, files, rows = read_index(job, model)
        if {int(f.stem) for f in files} != set(range(count)):
            raise ValueError("Incomplete ASR index")
        reps = group(rows)
    sounds = scan_audio(state["source"])
    for key, items in [("acoustic", sounds), ("repeats", reps)]:
        for r in items:
            for i in {int(r[k] // 45) for k in ("first_s", "second_s")}:
                if 0 <= i < count:
                    cues[i][key].append(r)
    silences = pauses(state["source"])
    for a, b in silences:
        cues[int(a // 45)]["quiet_s"].append([a, b])
    out = {
        "source_sha256": state["sha256"],
        "repeats": len(reps),
        "acoustic": len(sounds),
        "quiet_runs": len(silences),
        "blocks": cues,
    }
    target = job / "cues.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    print(
        count,
        "blocks",
        len(sounds),
        "acoustic cues",
        len(reps),
        "text cues",
        len(silences),
        "quiet runs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        help="Optional model with an existing complete local ASR index",
    )
    scan(**vars(p.parse_args()))
