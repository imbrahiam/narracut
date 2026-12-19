"""Assemble a raw-only first pass. The reference evaluator is a separate process."""

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest, write_spans
from narracut.asr.utterances import levels
from narracut.audio.edit_map import write_timeline
from narracut.review.listen import save
from narracut.review.preflight import words


def norm(text):
    return "".join(words(text))


def match(old, new):
    """Compare a possible restart to a prefix, tolerating unfinished words."""
    if not old or not new:
        return 0
    left = old[:50]
    right = new[: len(left) + 4]
    if right.startswith(left):
        return 1
    if left[:2] != right[:2] and left[:4] not in right[:7]:
        return 0
    score = SequenceMatcher(None, left, right[: len(left)], autojunk=False).ratio()
    common = 0
    for x, y in zip(left, right):
        if x != y:
            break
        common += 1
    if common >= 6:
        score = max(score, 0.65 + 0.29 * min(1, common / 12))
    return score


def candidates(parts):
    tokens = [[norm(w[2]) for w in p["words"]] for p in parts]
    for i, x in enumerate(tokens):
        best = None
        if not x:
            continue
        full = "".join(x)
        for j in range(i + 1, min(i + 6, len(parts))):
            if parts[j]["a"] - parts[i]["b"] > 2400:
                break
            if not tokens[j]:
                continue
            new = "".join(tokens[j])
            if j + 1 < len(parts):
                new += "".join(tokens[j + 1])
            for k in range(max(len(x) - 17, 0), len(x)):
                old = "".join(x[k:])
                if len(old) < 2:
                    continue
                sim = match(old, new)
                if sim < 0.45:
                    continue
                weight = sim + min(0.29, len(old) * 0.022) - 0.052 * (j - i - 1)
                if k == 0:
                    weight += 0.123
                if len(old) > len(new) + 6:
                    weight -= 0.26
                if k and len(old) < 5:
                    weight -= 0.24
                if j > i + 1 and len(old) < 7:
                    weight -= 0.28
                if k and len(old) < len(full) * 0.18:
                    weight -= 0.04
                if not best or weight > best[0]:
                    best = (weight, k, j)
        if best:
            yield i, *best


def reliable_restart(parts, i, k, j):
    """Only replace words heard again. Never delete intervening dialogue."""

    def tokens(p):
        return [norm(w[2]) for w in p["words"] if norm(w[2])]

    suffix = [norm(w[2]) for w in parts[i]["words"][k:] if norm(w[2])]
    new = tokens(parts[j])
    old = "".join(suffix)
    if not new or len(old) < 6 or len(suffix) < 2:
        return False
    # A shared name, subject or setup does not establish a retake.
    joined = "".join(new)
    if not joined.startswith(old):
        return False
    if len(suffix) < 4 and not parts[i]["text"].rstrip().endswith(("...", "…", "-")):
        return False
    if (
        not parts[i]["text"].rstrip().endswith(("...", "…", "-"))
        and new[: len(suffix)] != suffix
    ):
        return False
    for middle in parts[i + 1 : j]:
        text = norm(middle["text"])
        if text and not joined.startswith(text):
            return False
        if not text:
            return False
    return True


def auto(parts):
    drops = {}
    for i, score, k, j in reversed(list(candidates(parts))):
        if (
            score >= 1.02
            and (j == i + 1 or score >= 1.17)
            and j not in drops
            and reliable_restart(parts, i, k, j)
        ):
            drops[i] = k
            for n in range(i + 1, j):
                drops[n] = 0
    return drops


def boundary(db, frame, radius=12):
    index = round(frame / 240)
    a = max(0, index - radius)
    b = min(len(db), index + radius + 1)
    if a >= b:
        raise ValueError("Boundary outside waveform")
    scores = db[a:b] + np.abs(np.arange(a, b) - index) * 0.94
    return (a + int(np.argmin(scores))) * 240 + 120


def pad(energy, min_pad, max_pad):
    """Continue across soft consonants, stop at a sustained noise floor."""
    if len(energy) < min_pad:
        return len(energy)
    low = energy[:max_pad] < -45
    hits = np.flatnonzero(np.convolve(low.astype(int), np.ones(13), mode="valid") >= 12)
    if len(hits):
        return min(len(energy), max(min_pad, int(hits[0]) + 6))
    # Preserve quiet syllables when there is no sustained noise floor.
    return min(len(energy), max_pad)


def validate_choices(parts, annotations, frames):
    def check_index(value):
        if (
            not value.isdecimal()
            or str(int(value)) != value
            or not 0 <= int(value) < len(parts)
        ):
            raise ValueError("Invalid utterance index")
        return int(value)

    for key, k in annotations.get("overrides", {}).items():
        i = check_index(key)
        if k is not None and (
            type(k) is not int or k < 0 or k and k >= len(parts[i]["words"])
        ):
            raise ValueError("Invalid retained word count")
    for key, pair in annotations.get("edges", {}).items():
        check_index(key)
        if len(pair) != 2 or any(
            x is not None and (type(x) is not int or not 0 <= x <= frames) for x in pair
        ):
            raise ValueError("Invalid custom edge")
    for a, b in annotations.get("internal", []):
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= frames:
            raise ValueError("Invalid internal cut")


def assemble(parts, db, drops, edges=None, internal=None):
    spans = []
    edges = edges or {}
    for i, p in enumerate(parts):
        count = drops.get(i)

        a, b = p["a"], p["b"]
        prev = parts[i - 1]["b"] if i else 0
        nxt = parts[i + 1]["a"] if i + 1 < len(parts) else len(db)
        if not 0 <= prev <= a < b <= nxt <= len(db):
            raise ValueError("Unordered utterances")
        if count == 0:
            if str(i) in edges:
                raise ValueError("Cannot move a deleted utterance")
            continue
        start = a - pad(db[prev:a][::-1], 9, 34)
        stop = b + pad(db[b:nxt], 10, 57)
        left = start * 240
        right = stop * 240
        if count is not None:
            if not 0 < count < len(p["words"]):
                raise ValueError(f"Bad word index {i}")
            w = p["words"]
            edge = (w[count - 1][1] + w[count][0]) // 2
            right = boundary(db, edge)
        if str(i) in edges:
            x, y = edges[str(i)]
            left = left if x is None else x
            right = right if y is None else y
        if right - left < 480:
            raise ValueError(f"Degenerate segment {i}")
        if (
            spans
            and left - spans[-1][1] < 2400
            and drops.get(i - 1) is None
            and str(i) not in edges
            and str(i - 1) not in edges
        ):
            spans[-1] = (spans[-1][0], right)
        else:
            spans.append((left, right))
    if internal:
        for a, b in internal:
            if not any(x + 480 <= a < b <= y - 480 for x, y in spans):
                raise ValueError(f"Bad interior edit {a},{b}")
            if not any(p["a"] * 240 <= a < b <= p["b"] * 240 for p in parts):
                raise ValueError(f"Bad interior edit {a},{b}")
            spans = [
                s
                for x, y in spans
                for s in ([(x, a), (b, y)] if x < a < b < y else [(x, y)])
            ]
    return spans


def run(source, utterances, out, decisions=None):
    spec = json.loads(utterances.read_text(encoding="utf-8"))
    sha = digest(source)
    if sha != spec["source_sha256"]:
        raise ValueError("Wrong raw recording")
    parts = spec["parts"]
    drops = auto(parts)
    annotations = {}
    if decisions:
        annotations = json.loads(decisions.read_text(encoding="utf-8"))
        if annotations["utterances_sha256"] != digest(utterances):
            raise ValueError("Wrong annotations")
        validate_choices(parts, annotations, spec["frames"])
        if annotations.get("mode", "adjust") == "explicit":
            drops = {}
        elif annotations.get("mode", "adjust") != "adjust":
            raise ValueError("Invalid decisions mode")
        for i, k in annotations.get("overrides", {}).items():
            if k is None:
                drops.pop(int(i), None)
            else:
                drops[int(i)] = k
    with sf.SoundFile(source) as f:
        if f.samplerate != 48000 or f.frames != spec["frames"] or f.subtype != "PCM_16":
            raise ValueError("Invalid format")
        spans = assemble(
            parts,
            levels(f),
            drops,
            annotations.get("edges"),
            annotations.get("internal"),
        )
        if not spans or any(
            a < 0 or b - a <= 288 or b > f.frames or (i and a < spans[i - 1][1])
            for i, (a, b) in enumerate(spans)
        ):
            raise ValueError("Invalid plan")
        out.mkdir(parents=True)
        save(
            out / "plan.json",
            {
                "source_sha256": sha,
                "asr_sha256": digest(utterances),
                "decisions_sha256": digest(decisions) if decisions else None,
                "drops": drops,
                "spans": spans,
            },
        )
        write_spans(out, f, spans)
        write_timeline(out, spans, 48000)
        if digest(source) != sha:
            raise ValueError("Source changed during render")
        if decisions:
            (out / "decisions.json").write_bytes(decisions.read_bytes())
    save(
        out / "raw.json",
        {
            "source": str(source.resolve()),
            "source_sha256": sha,
            "edit_sha256": digest(out / "edit.wav"),
            "map_sha256_output": digest(out / "timeline.csv"),
            "plan_sha256": digest(out / "plan.json"),
            "frames": sf.info(out / "edit.wav").frames,
            "status": "raw only, pending review",
        },
    )
    print(len(spans), sf.info(out / "edit.wav").duration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "utterances", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--decisions", type=Path)
    run(**vars(parser.parse_args()))
