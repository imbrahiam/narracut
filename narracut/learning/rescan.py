"""Re-decode active holes on either side of a pause to expose collapsed restarts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.literal import load_model, needs_retry, transcribe_part
from narracut.asr.utterances import levels
from narracut.audio.raw_edit import assemble, norm, validate_choices
from narracut.learning.verifier import read
from narracut.review.listen import save


def split_point(db, a, b):
    if b - a < 16800:
        return None
    indices = np.arange(a // 240 + 8, b // 240 - 8)
    # Prefer a sustained valley with substantial activity on both sides.
    selected = [
        n
        for n in indices
        if db[n] < -40
        and np.sum(db[n - 4 : n + 5] < -36) >= 7
        and np.sum(db[a // 240 : n] > -35) >= 12
        and np.sum(db[n : b // 240] > -35) >= 12
    ]
    if not selected:
        return None
    return int(min(selected, key=lambda n: np.mean(db[n - 3 : n + 4]))) * 240 + 120


def duplicated(left, right, original, previous_attempt=""):
    if needs_retry(left) or needs_retry(right):
        return False
    before = [norm(w["text"]) for w in left["words"]]
    after = [norm(w["text"]) for w in right["words"]]
    if len(before) < 3 or len(after) < len(before) or not all(before) or not all(after):
        return False
    if not norm(original).startswith("".join(after[: len(before)])):
        return False
    if len(before) == len(after):
        # For a full repetition require a third, previously rejected take and agreement
        # except for a single plural suffix. Otherwise it could be intentional emphasis.
        differences = [(a, b) for a, b in zip(before, after) if a != b]
        return (
            len(before) >= 5
            and norm(previous_attempt) == "".join(after)
            and len(differences) <= 1
            and all(a.rstrip("s") == b.rstrip("s") for a, b in differences)
        )
    if len("".join(before[:-1])) < 6 or before[:-1] != after[: len(before) - 1]:
        return False
    if "".join(after).startswith("".join(before)):
        return True

    # A truncated word may be transcribed as a different Spanish spelling.
    # Check consonants up to the point where the first take stopped.
    def onset(word):
        word = word.replace("ge", "je").replace("gi", "ji")
        consonants = "".join(c for c in word if c not in "aeiouy")
        return "".join(
            c for i, c in enumerate(consonants) if i == 0 or c != consonants[i - 1]
        )

    a, b = before[-1], after[len(before) - 1]
    return (
        len(before) >= 5
        and len(a) < len(b)
        and len(onset(a)) >= 2
        and onset(b).startswith(onset(a))
    )


def generate(source, utterances, proposals, context, encoder, out):
    spec = read(utterances)
    parent = read(context / "frozen.json")
    frozen = read(proposals / "frozen.json")
    decisions = read(context / "context.json")
    if not (
        digest(source) == spec["source_sha256"] == parent["source"] == frozen["source"]
        and digest(utterances) == decisions["utterances_sha256"]
        and decisions["mode"] == "explicit"
        and digest(context / "context.json") == parent["decisions"]
        and digest(proposals / "frozen.json") == parent["parent"]
        and digest(proposals / "review.csv") == frozen["review"]
        and frozen["source"] not in frozen["training_sources"]
    ):
        raise ValueError("Invalid rescan inputs")
    if out.exists():
        raise FileExistsError(out)
    parts = spec["parts"]
    edges = dict(decisions["edges"])
    records = []
    events = []
    net = None
    weights = digest(encoder / "model.safetensors")
    with sf.SoundFile(source) as f, (proposals / "review.csv").open(encoding="utf-8") as stream:
        db = levels(f)
        for row in csv.DictReader(stream):
            if row["reason"] != "active_gap":
                continue
            i, a, b = [int(row[key]) for key in ("unit", "a", "b")]
            part = parts[i]
            start, end = part["a"] * 240, part["b"] * 240
            if (
                str(i) in decisions["overrides"]
                or str(i) in edges
                or not start < a < b < end
                or any(start <= x < end for x, _ in decisions["internal"])
            ):
                continue
            split = split_point(db, a, b)
            if split is None:
                continue
            if net is None:
                net = load_model(encoder)
            left = transcribe_part(net, f, max(0, start - 4080), split)
            right = transcribe_part(net, f, split, min(f.frames, end + 4800))
            previous = (
                parts[i - 1]["text"]
                if i and decisions["overrides"].get(str(i - 1)) == 0
                else ""
            )
            match = duplicated(left, right, part["text"], previous)
            records.append(
                {
                    "unit": i,
                    "split": split,
                    "left": left,
                    "right": right,
                    "matched": match,
                }
            )
            print(i, match, left["text"][-70:], right["text"][:72], flush=True)
            if match:
                edges[str(i)] = [split, None]
                events.append([i, i, "collapsed_prefix"])
    result = {**decisions, "edges": edges}
    validate_choices(parts, result, spec["frames"])
    spans = assemble(
        parts,
        db,
        {int(k): v for k, v in result["overrides"].items()},
        edges,
        result["internal"],
    )
    if not spans or any(
        b - a < 480 or i and a < spans[i - 1][1] for i, (a, b) in enumerate(spans)
    ):
        raise ValueError("Invalid rescan spans")
    out.mkdir(parents=True)
    save(out / "readings.json", records)
    save(out / "context.json", result)
    save(
        out / "frozen.json",
        {
            **parent,
            "decisions": digest(out / "context.json"),
            "context": digest(context / "frozen.json"),
            "rescan": digest(Path(__file__)),
            "encoder": weights,
            "readings": digest(out / "readings.json"),
            "events": parent["events"] + events,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "utterances", "proposals", "context", "encoder", "out"):
        p.add_argument(field, type=Path)
    generate(**vars(p.parse_args()))
