"""Evidence for a second opinion, from raw speech and two ASR segmentations."""

import argparse
import json
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.audio.raw_edit import norm
from narracut.learning.encode import tokens
from narracut.learning.features import load, read_parts, repetition, shifted
from narracut.learning.policy import groups
from narracut.review.listen import save


def aligned_words(spec, transcript, units):
    settings = transcript["settings"]
    if (
        settings["source_sha256"] != spec["source_sha256"]
        or settings["files"]["model.safetensors"] != spec["weights"]
        or settings["language"] != "es"
        or settings["mode"] != "verbatim"
        or settings["seconds"] != 23
        or transcript["frames"] != spec["frames"]
        or transcript["rate"] != 48000
    ):
        raise ValueError("Wrong long-context ASR")
    rows = [w for part in transcript["parts"] for w in part["words"]]
    centers = np.array([(w["start"] + w["end"]) // 2 for w in rows], dtype=np.int64)
    if np.any(np.diff(centers) < 0):
        raise ValueError("Disordered ASR")
    lo = np.searchsorted(centers, units[:, 2])
    hi = np.searchsorted(centers, units[:, 3])
    return ["".join(norm(w["text"]) for w in rows[a:b]) for a, b in zip(lo, hi)]


def pair_features(parts, units, states, alternate):
    """Match each possible suffix to later takes and propagate its evidence to its words."""
    from rapidfuzz.distance import Indel, Prefix

    text = [norm(w) for _, _, _, w in tokens(parts)]
    ranges = list(groups(units))
    starts = [a for _, a, _ in ranges]
    x = []
    targets = np.full(len(units), -1, np.int32)
    for i, a, b in ranges:
        final = parts[i]["text"].rstrip()
        # Transcription windows may omit a failed take entirely.
        old = "".join(text[a:b])
        alt = "".join(alternate[a:b])
        candidates = [
            c
            for c in starts[i + 1 : i + 11]
            if c - a <= 64 and units[c, 2] - units[b - 1, 3] < 30 * 48000
        ]
        best = np.zeros(13)
        whole = None
        rows = []
        for k in range(a, b):
            end = "".join(text[k:b])
            n = b - k
            length = len(end)
            alt_end = "".join(alternate[k:b])
            local = np.zeros(13)
            target = -1
            if length:
                for c in candidates:
                    right = "".join(text[c : c + min(n + 4, 32)])
                    if not right:
                        continue
                    partial = right[:length]
                    similarity = Indel.normalized_similarity(end, partial)
                    prefix = Prefix.similarity(end, right)
                    common = prefix / length
                    distance = int(units[c, 0]) - i
                    strength = (
                        similarity
                        + 0.20 * common
                        + 0.06 * min(length, 16) / 16
                        - 0.035 * (distance - 1)
                    )
                    if strength <= local[0]:
                        continue
                    m = min(n, len(text) - c, 16)
                    acoustic = np.einsum(
                        "ijk,ijk->ij", states[k : k + m], states[c : c + m]
                    )
                    local = np.array(
                        [
                            strength,
                            similarity,
                            common,
                            prefix,
                            distance,
                            length,
                            length * similarity,
                            n,
                            (units[c, 2] - units[b - 1, 3]) / 48000,
                            float(text[k] == text[c]),
                            float(right.startswith(end)),
                            *acoustic.mean(0),
                        ]
                    )
                    target = c
            targets[k] = target
            if k == a:
                whole = local
            if (
                local[0] + min(16, local[6]) * 0.013
                > best[0] + min(16, best[6]) * 0.013
            ):
                best = local
            rows.append(
                [
                    *local,
                    *best,
                    *whole,
                    len(alt_end),
                    len(alt_end) / (length + 1),
                    Indel.normalized_similarity(end, alt_end),
                    len(alt),
                    len(alt) / (len(old) + 1),
                    Indel.normalized_similarity(old, alt),
                    Indel.normalized_similarity(text[k], alternate[k]),
                    bool(alternate[k]),
                    final.endswith(("...", "…", "-")),
                    final.endswith((".", "?", "!")),
                    len(text[a]),
                    len(text[b - 1]),
                    len(old),
                    len(end),
                    b - k,
                    k - a,
                    *[
                        parts[j]["text"].endswith(("...", "…", "-"))
                        if 0 <= j < len(parts)
                        else False
                        for j in (i - 1, i + 1, i + 2)
                    ],
                ]
            )
        # Inform earlier words of strong later matches, to protect unique setup.
        peak = max(range(b - a), key=lambda j: rows[j][0] + min(16, rows[j][6]) * 0.013)
        for j, row in enumerate(rows):
            x.append([*row, *rows[peak][:13], j - peak])
    return np.asarray(x, dtype=np.float32), targets


def build(folder, utterances, literal, second):
    spec, meta = read_parts(utterances, folder)
    _, units, base = load(folder)
    other = json.loads((second / "encoder.json").read_text(encoding="utf-8"))
    if not (
        other["source"] == meta["source"]
        and other["utterances"] == meta["utterances"]
        and other["alignment_weights"] == meta["weights"]
        and other["weights"] != meta["weights"]
        and other["states"] == digest(second / "states.npy")
    ):
        raise ValueError("Mismatched second encoder")
    states = np.load(second / "states.npy").astype(np.float32)
    if states.shape[:2] != (len(units), 2):
        raise ValueError("Missing second pass")
    alternate = aligned_words(spec, json.loads(literal.read_text(encoding="utf-8")), units)
    x, targets = pair_features(spec["parts"], units, states, alternate)
    # Pool full encoder vectors over context. Use only the first pass timing and lexical columns.
    lexical = base[:, [*range(19), 21, 22, 23, 27, 28, 29]]

    words = [norm(w) for _, _, _, w in tokens(spec["parts"])]
    vocab = {word: j + 1 for j, word in enumerate(sorted(set(words))) if word}
    ids = np.array([vocab.get(w, 0) for w in words])
    sim = repetition(ids, units[:, 2], states)
    context = np.column_stack([lexical, sim])
    data = np.column_stack([x, context, *[shifted(context, k) for k in (-2, -1, 1, 2)]])
    if not np.isfinite(data).all():
        raise ValueError("Invalid pair features")
    target = second / "pairs.npz"
    if target.exists():
        raise FileExistsError(target)
    np.savez(target, x=data, targets=targets)
    save(
        second / "pairs.json",
        {
            "source": meta["source"],
            "utterances": meta["utterances"],
            "first": digest(folder / "features.json"),
            "literal": digest(literal),
            "second": digest(second / "encoder.json"),
            "pairs": digest(target),
            "version": 1,
        },
    )
    print(data.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "utterances", "literal", "second"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
