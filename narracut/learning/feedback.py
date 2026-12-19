"""Collect explicit corrections from raw listening. Blank decisions never become labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.learning.policy import groups
from narracut.review.listen import save


def verify(folder, utterances, predictions):
    freeze = json.loads((predictions / "frozen.json").read_text(encoding="utf-8"))
    spec = json.loads(utterances.read_text(encoding="utf-8"))
    meta = json.loads((folder / "encoder.json").read_text(encoding="utf-8"))
    features = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    if not (
        spec["source_sha256"] == freeze["source"] == meta["source"]
        and digest(utterances) == meta["utterances"]
        and digest(folder / "features.json") == freeze["features"]
        and digest(folder / "encoder.json") == features["encoder"]
        and digest(folder / "features.npz") == features["data"]
        and digest(predictions / "scores.npz") == freeze["scores"]
    ):
        raise ValueError("Review inputs changed")
    return spec


def queue(folder, utterances, predictions, output):
    spec = verify(folder, utterances, predictions)
    asr_hash = digest(utterances)
    parts = spec["parts"]
    with np.load(folder / "features.npz") as data:
        units = data["units"]
    with np.load(predictions / "scores.npz") as scores:
        text, voice = scores["timing_text"], scores["multimodal"]
    ranked = []
    rng = np.random.default_rng(135)
    for i, a, b in groups(units):
        part = parts[i]
        disagreement = float(np.abs(voice[a:b] - text[a:b]).max())
        uncertainty = float(1 - np.min(abs(voice[a:b] - 0.5)) * 2)
        audit = rng.random() < 0.05
        priority = max(disagreement, uncertainty, 0.9 if audit else 0)
        ranked.append(
            (
                priority,
                [
                    spec["source_sha256"],
                    asr_hash,
                    i,
                    part["a"] / 200,
                    part["b"] / 200,
                    len(part["words"]),
                    "sample" if audit else "review",
                    " | ".join(q["text"] for q in parts[max(0, i - 1) : i + 2]),
                    "",
                    "",
                ],
            )
        )
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "source_sha256",
                "utterances_sha256",
                "unit",
                "start_s",
                "end_s",
                "word_count",
                "selection",
                "context",
                "decision",
                "note",
            ]
        )
        writer.writerows(row for _, row in sorted(ranked, key=lambda pair: -pair[0]))


def collect(folder, utterances, predictions, sheet, output):
    spec = verify(folder, utterances, predictions)
    annotations = {}
    asr_hash = digest(utterances)
    seen = set()
    with sheet.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            i = int(row["unit"])
            if (
                row["source_sha256"] != spec["source_sha256"]
                or row.get("utterances_sha256") != asr_hash
                or i in seen
                or not 0 <= i < len(spec["parts"])
            ):
                raise ValueError("Invalid source or duplicate annotation")
            part = spec["parts"][i]
            if (
                float(row["start_s"]) != part["a"] / 200
                or float(row["end_s"]) != part["b"] / 200
                or int(row["word_count"]) != len(part["words"])
            ):
                raise ValueError("Review row does not match utterance")
            seen.add(i)
            action = row["decision"].strip().casefold()
            if not action:
                continue
            count = len(spec["parts"][i]["words"])
            if action == "keep":
                k = None
            elif action == "drop":
                k = 0
            elif action.isdecimal() and 0 < int(action) < count:
                k = int(action)
            else:
                raise ValueError(f"Bad decision on unit {i}")
            annotations[i] = k
    if not annotations or output.exists():
        raise ValueError("Need explicit reviews and a new output")
    save(
        output,
        {
            "source": spec["source_sha256"],
            "utterances_sha256": asr_hash,
            "mode": "explicit",
            "review": digest(sheet),
            "frozen": digest(predictions / "frozen.json"),
            "overrides": annotations,
        },
    )


def supervised(path, meta, units):
    feedback = json.loads(path.read_text(encoding="utf-8"))
    if (meta["source"], meta["utterances"]) != (
        feedback["source"],
        feedback["utterances_sha256"],
    ):
        raise ValueError("Feedback recording mismatch")
    y = np.full(len(units), -1, dtype=np.int32)
    if (
        feedback["mode"] != "explicit"
        or feedback.get("edges")
        or feedback.get("internal")
    ):
        raise ValueError("Expected explicit suffix reviews")
    annotated = feedback["overrides"]
    matched = 0
    for i, a, b in groups(units):
        if str(i) not in annotated:
            continue
        k = annotated[str(i)]
        if k is not None and (type(k) is not int or not 0 <= k < b - a):
            raise ValueError("Invalid reviewed boundary")
        y[a:b] = 0 if k is None else (np.arange(b - a) >= k)
        matched += 1
    if matched != len(annotated) or not matched:
        raise ValueError("Missing review units")
    return y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "utterances", "predictions", "sheet"):
        p.add_argument(name, type=Path)
    p.add_argument("--collect", type=Path)
    args = p.parse_args()
    if args.collect:
        collect(
            args.folder, args.utterances, args.predictions, args.sheet, args.collect
        )
    else:
        queue(args.folder, args.utterances, args.predictions, args.sheet)
