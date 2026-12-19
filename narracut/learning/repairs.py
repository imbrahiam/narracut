"""Rank within-utterance restarts from explicit sample annotations on raw audio."""

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
from scipy.optimize import minimize
from scipy.special import expit

from narracut import digest
from narracut.asr.utterances import levels, validate_timing
from narracut.audio.raw_edit import assemble, norm, validate_choices
from narracut.learning.verifier import read, repeated_inside
from narracut.review.listen import save
from narracut.studio import activity


def candidates(part):
    words = [norm(w) for _, _, w in part["words"]]
    pairs = {(j, k) for j, k, _ in repeated_inside(part)}
    # Include partially uttered words, e.g. "para transmitir para transmitirle".
    for j, word in enumerate(words):
        if not word:
            continue
        for k in range(j + 1, min(j + 13, len(words))):
            if words[k] != word:
                continue
            old = "".join(words[j:k])
            new = "".join(words[k : k + k - j + 2])
            if (len(old) >= 5 and new.startswith(old)) or (
                k == j + 2
                and len(words[j + 1]) >= 3
                and any(t.startswith(words[j + 1]) for t in words[k + 1 : k + 5])
            ):
                pairs.add((j, k))
    return sorted(pairs)


FUNCTION_WORDS = frozenset(
    {"a", "con", "de", "que", "el", "la", "y", "o", "en", "para"}
)


def features(part, j, k, version=1):
    w = part["words"]
    old = "".join(norm(t) for _, _, t in w[j:k])
    new = "".join(norm(t) for _, _, t in w[k : k + k - j])
    gap = w[k][0] - w[k - 1][1]
    first = w[k - 1][1] - w[j][0]
    second = w[min(len(w) - 1, 2 * k - j - 1)][1] - w[k][0]
    values = [
        j == 0,
        min(k - j, 4),
        new.startswith(old),
        min(len(old), 14),
        w[k - 1][2].endswith((",", "?", "!", ".", "…")),
        min(gap / 4800, 2),
        np.log((first + 240) / (second + 240)),
        min(len(w) - k, 6),
        norm(w[j][2]) in FUNCTION_WORDS,
    ]
    if version == 2:
        # Keep the broad pause feature and resolve short hesitations separately.
        # Repeated content words in isolation may be deliberate emphasis.
        values.extend(
            [
                min(gap / 2400, 1),
                new.startswith(old) and (k - j > 1 or old in FUNCTION_WORDS),
            ]
        )
    elif version != 1:
        raise ValueError("Unknown restart model version")
    return values


def annotations(spec, doc, version=1):
    """Only labelled pairs count. A positive must cover the attempt and spare the retry."""
    seen = set()
    for row in doc["rows"]:
        action = row["action"]
        if not action:
            continue
        i, j, k = (row[key] for key in ("unit", "first", "resume"))
        if (
            any(type(v) is not int for v in (i, j, k))
            or not 0 <= i < len(spec["parts"])
            or (i, j, k) in seen
            or action not in ("keep", "remove")
        ):
            raise ValueError("Invalid or duplicate label")
        seen.add((i, j, k))
        part = spec["parts"][i]
        w = part["words"]
        validate_timing(part, spec["frames"])
        if (j, k) not in candidates(part):
            raise ValueError(f"Unmatched repair label {i}/{j}/{k}")
        cut = row.get("cut")
        offsets = None
        if action == "remove":
            if (
                not isinstance(cut, list)
                or len(cut) != 2
                or any(type(v) is not int for v in cut)
            ):
                raise ValueError("Expected source sample range")
            a, b = cut
            centers = [(l + r) // 2 for l, r, _ in w]
            if not (
                (centers[j - 1] + 1 if j else max(0, (part["a"] - 17) * 240))
                <= a
                <= centers[j]
                and a < b
                and centers[k - 1] < b <= centers[k]
            ):
                raise ValueError(
                    f"Cut destroys neighboring speech or misses attempt {i}"
                )
            offsets = (a - w[j][0] if j else None, b - w[k][0])
        elif cut is not None:
            raise ValueError("Keep must not have a cut")
        yield i, features(part, j, k, version), int(action == "remove"), offsets


def learn(x, y):
    if len(np.unique(y)) < 2:
        raise ValueError("Both classes required")
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.25)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])

    def loss(beta):
        z = design @ beta
        penalty = np.r_[0.0, beta[1:]] * 3
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * (beta @ penalty), design.T @ (
            expit(z) - y
        ) + penalty

    opt = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise ValueError(opt.message)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": opt.x.tolist()}


def probability(x, model):
    data = (np.asarray(x) - model["mean"]) / model["scale"]
    return expit(model["coef"][0] + data @ model["coef"][1:])


def validation(x, y, groups):
    """All candidates from an utterance must stay in one fold, including scaling."""
    pred = np.zeros(len(y))
    for group in np.unique(groups):
        test = groups == group
        if len(np.unique(y[~test])) < 2:
            return None
        pred[test] = probability(x[test], learn(x[~test], y[~test]))
    result = {
        str(t): {
            "correct_removals": int(((pred >= t) & (y == 1)).sum()),
            "false_removals": int(((pred >= t) & (y == 0)).sum()),
        }
        for t in (0.5, 0.8)
    }
    result["brier"] = float(np.mean((pred - y) ** 2))
    result["folds"] = len(np.unique(groups))
    return result


def fit(utterances, labels, out, *, version=1):
    spec, doc = read(utterances), read(labels)
    if (
        doc["source"] != spec["source_sha256"]
        or doc["utterances"] != digest(utterances)
        or not doc["session"].strip()
    ):
        raise ValueError("Wrong training audio or alignment")
    rows = list(annotations(spec, doc, version))
    groups = np.array([r[0] for r in rows])
    x = np.array([r[1] for r in rows], float)
    y = np.array([r[2] for r in rows])
    held_out = validation(x, y, groups)
    if not held_out:
        raise ValueError("Both classes required outside each held-out utterance")
    offsets = [r[3] for r in rows if r[3] is not None]
    start = [a for a, b in offsets if a is not None]
    result = {
        "version": version,
        "source": doc["source"],
        "session": doc["session"],
        "utterances": digest(utterances),
        "labels": digest(labels),
        "code": digest(Path(__file__)),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "model": learn(x, y),
        "offsets": [
            int(np.median(start)) if start else 0,
            int(np.median([b for a, b in offsets])),
        ],
        "threshold": 0.8,
        "examples": len(rows),
        "positive": int(y.sum()),
        "leave_one_utterance_out": held_out,
        "leave_one_block_out": validation(x, y, groups * 5 // len(spec["parts"])),
        "scope": "Assisted raw listening, selected examples within one recording. Uncalibrated scores.",
    }
    out.mkdir(parents=True)
    save(out / "model.json", result)
    print(result)


def quiet_edge(db, frame):
    """Require a local valley for an automatic splice, even with confident text."""
    center = round(frame / 240)
    left, right = max(0, center - 12), min(len(db), center + 13)
    indices = np.arange(left, right)
    quiet = indices[db[left:right] < -36]
    if not len(quiet):
        return None
    best = quiet[np.argmin(db[quiet] + np.abs(quiet - center) * 0.9)]
    return int(best) * 240 + 120


def gaps(part, db):
    """Use activity on either channel to flag even short untranscribed intervals."""
    a, b = part["a"] * 240, part["b"] * 240
    prev = a
    for left, right, _ in [*part["words"], (b, b, "")]:
        stop = min(b, left)
        if stop - prev >= 5760 and np.sum(db[prev // 240 : stop // 240] > -35) >= 12:
            yield prev, stop
        prev = max(prev, right)


def propose(parts, db, base, model):
    drops = {int(i): k for i, k in base["overrides"].items()}
    edges, internal, review = {}, [], []
    for i, part in enumerate(parts):
        validate_timing(part, len(db) * 240 + 239)
        w = part["words"]
        limit = drops.get(i, len(w))
        holes = list(gaps(part, db))
        for a, b in holes:
            review.append([i, "active_gap", None, None, a, b, None, part["text"]])
        if not w:
            review.append(
                [
                    i,
                    "unaligned",
                    None,
                    None,
                    part["a"] * 240,
                    part["b"] * 240,
                    None,
                    part["text"],
                ]
            )
        if 0 < limit < len(w):
            edge = (w[limit - 1][1] + w[limit][0]) // 2
            if quiet_edge(db, edge) is None:
                review.append(
                    [i, "voiced_suffix", limit, None, edge, edge, None, part["text"]]
                )
        pairs = candidates(part)
        for j, k in pairs:
            p = float(
                probability(
                    features(part, j, k, model.get("version", 1)), model["model"]
                )
            )
            a = quiet_edge(db, w[j][0] + model["offsets"][0]) if j else part["a"] * 240
            b = quiet_edge(db, w[k][0] + model["offsets"][1])
            reason = "review"
            # A suffix may coexist only if the entire replacement survives.
            fragment = "".join(norm(t) for _, _, t in w[j:k])
            replacement = "".join(norm(t) for _, _, t in w[k : 2 * k - j])
            function_word = fragment in FUNCTION_WORDS
            if limit <= 2 * k - j:
                reason = "prior_cut"
            elif len(pairs) > 1:
                reason = "competing"
            elif a is None or b is None:
                reason = "voiced_edge"
            elif any(l < b and r > a for l, r in holes):
                reason = "alignment_gap"
            elif (
                p >= model["threshold"]
                and (k - j >= 2 or function_word)
                and replacement.startswith(fragment)
            ):
                centers = [(l + r) // 2 for l, r, _ in w]
                if (
                    (not j or centers[j - 1] < a and a - part["a"] * 240 >= 2400)
                    and a <= centers[j]
                    and centers[k - 1] < b < centers[k]
                    and part["b"] * 240 - b >= 2400
                    and a < b
                ):
                    if j:
                        internal.append([a, b])
                        reason = "internal"
                    else:
                        edges[str(i)] = [b, None]
                        reason = "prefix"
            review.append([i, reason, j, k, a, b, round(p, 5), part["text"]])
    return {**base, "edges": edges, "internal": internal}, review


@activity.track("repairs")
def predict(source, utterances, proposals, model, session, out):
    spec = read(utterances)
    meta = read(model / "model.json")
    frozen = read(proposals / "frozen.json")
    path = proposals / "boundary-blend.json"
    base = read(path)
    if not (
        session.strip()
        and session.strip().casefold() != meta["session"].strip().casefold()
        and meta["version"] in (1, 2)
        and digest(source) == spec["source_sha256"] == frozen["source"]
        and frozen["source"]
        not in {
            meta["source"],
            frozen["training_source"],
            *frozen.get("feedback_sources", []),
        }
        and digest(path) == frozen["decisions"]["boundary-blend"]
        and digest(utterances) == base["utterances_sha256"]
        and base["mode"] == "explicit"
        and not base.get("edges")
        and not base.get("internal")
    ):
        raise ValueError("Training overlap or stale inputs")
    with sf.SoundFile(source) as f:
        if f.frames != spec["frames"] or f.samplerate != 48000 or f.subtype != "PCM_16":
            raise ValueError("Expected original PCM16")
        db = levels(f)
    parts = spec["parts"]
    validate_choices(parts, base, spec["frames"])
    result, review = propose(parts, db, base, meta)
    validate_choices(parts, result, spec["frames"])
    spans = assemble(
        parts,
        db,
        {int(i): k for i, k in base["overrides"].items()},
        result["edges"],
        result["internal"],
    )
    if not spans or any(
        b - a < 480 or (i and a < spans[i - 1][1]) for i, (a, b) in enumerate(spans)
    ):
        raise ValueError("Invalid automatic spans")
    out.mkdir(parents=True)
    save(out / "repairs.json", result)
    with (out / "review.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["unit", "reason", "first", "resume", "a", "b", "score", "text"]
        )
        writer.writerows(review)
    save(
        out / "frozen.json",
        {
            "source": frozen["source"],
            "session": session,
            "training_sources": sorted(
                {
                    meta["source"],
                    frozen["training_source"],
                    *frozen.get("feedback_sources", []),
                }
            ),
            "model": digest(model / "model.json"),
            "parent": digest(proposals / "frozen.json"),
            "code": digest(Path(__file__)),
            "raw_edit": digest(Path(__file__).parents[1] / "audio/raw_edit.py"),
            "decisions": digest(out / "repairs.json"),
            "review": digest(out / "review.csv"),
        },
    )
    print(len(spans), len(review), len(result["edges"]), len(result["internal"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="mode")
    for name, fields in [
        ("fit", "utterances labels out"),
        ("predict", "source utterances proposals model session out"),
    ]:
        cmd = sub.add_parser(name)
        if name == "fit":
            cmd.add_argument("--version", type=int, choices=(1, 2), default=1)
        for field in fields.split():
            cmd.add_argument(field, type=str if field == "session" else Path)
    args = vars(p.parse_args())
    (fit if args.pop("mode") == "fit" else predict)(**args)
