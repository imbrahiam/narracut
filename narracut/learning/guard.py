"""Veto risky inherited suffixes before rendering a repair proposal."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.utterances import levels
from narracut.audio.raw_edit import assemble, boundary, validate_choices
from narracut.learning.repairs import gaps
from narracut.learning.verifier import read
from narracut.review.listen import save
from narracut.studio import activity


def guard(parts, db, choices):
    """Keep the original unless the inherited deletion passes basic acoustic checks."""
    kept = {}
    veto = {}
    for key, count in choices["overrides"].items():
        part = parts[int(key)]
        words = part["words"]
        if not words:
            veto[key] = "unaligned"
            continue
        if count:
            before, after = words[count - 1], words[count]
            edge = boundary(db, (before[1] + after[0]) // 2)
            index = edge // 240
            if db[index] >= -36 or np.sum(db[max(0, index - 1) : index + 2] < -36) < 2:
                veto[key] = "voiced"
                continue
            if not sum(before[:2]) // 2 + 144 <= edge <= sum(after[:2]) // 2 - 144:
                veto[key] = "neighbor"
                continue
        else:
            edge = part["a"] * 240
        if any(b > edge for _, b in gaps(part, db)):
            veto[key] = "active_gap"
            continue
        kept[key] = count
    return {**choices, "overrides": kept}, veto


@activity.track("guard", "source")
def generate(source, utterances, proposals, out):
    spec = read(utterances)
    frozen = read(proposals / "frozen.json")
    choices = read(proposals / "repairs.json")
    if not (
        digest(source) == frozen["source"] == spec["source_sha256"]
        and digest(utterances) == choices["utterances_sha256"]
        and digest(proposals / "repairs.json") == frozen["decisions"]
        and frozen["source"] not in frozen["training_sources"]
        and choices["mode"] == "explicit"
    ):
        raise ValueError("Stale repair inputs")
    parts = spec["parts"]
    validate_choices(parts, choices, spec["frames"])
    with sf.SoundFile(source) as f:
        db = levels(f)
    guarded, veto = guard(parts, db, choices)
    spans = assemble(
        parts,
        db,
        {int(k): v for k, v in guarded["overrides"].items()},
        guarded["edges"],
        guarded["internal"],
    )
    if not spans or any(
        b - a < 480 or i and a < spans[i - 1][1] for i, (a, b) in enumerate(spans)
    ):
        raise ValueError("Invalid guarded plan")
    out.mkdir(parents=True)
    save(out / "guarded.json", guarded)
    save(out / "veto.json", veto)
    save(
        out / "frozen.json",
        {
            "parent": digest(proposals / "frozen.json"),
            "decisions": digest(out / "guarded.json"),
            "veto": digest(out / "veto.json"),
            "code": digest(Path(__file__)),
        },
    )
    print(len(spans), Counter(veto.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "utterances", "proposals", "out"):
        p.add_argument(field, type=Path)
    generate(**vars(p.parse_args()))
