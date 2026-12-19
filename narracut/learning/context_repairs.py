"""Experimental raw-only second opinion on short restarts and production asides."""

import argparse
import csv
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.asr.utterances import levels
from narracut.audio.raw_edit import assemble, norm, validate_choices
from narracut.learning.repairs import gaps, quiet_edge
from narracut.learning.verifier import read
from narracut.review.listen import save
from narracut.studio import activity


def isolated_asides(parts, alternate, drops, db):
    """Match the entire isolated passage, never a phrase inside a longer sentence."""
    for i, part in enumerate(parts):
        if not i or str(i) in drops or part["a"] - parts[i - 1]["b"] < 36:
            continue
        for j in range(i, min(i + 3, len(parts) - 1)):
            if str(j) in drops or (j > i and parts[j]["a"] - parts[j - 1]["b"] > 80):
                break
            if (
                parts[j + 1]["a"] - parts[j]["b"] < 36
                or parts[j]["b"] - part["a"] > 500
            ):
                continue
            long = "".join(alternate[i : j + 1])
            short = "".join(norm(p["text"]) for p in parts[i : j + 1])
            # A noise burst before a technical aside is easy to miss in the short ASR.
            if (
                long
                in {"semefuelavoz", "jodersemefuelavoz", "mequedesinvoz", "metrabe"}
                and any(a <= part["a"] * 240 + 2400 for a, b in gaps(part, db))
                and parts[j + 1]["a"] - parts[j]["b"] >= 100
            ):
                yield i, j, "technical_aside"
                break
            if short == long and long in {
                "meequivoque",
                "otalvezmeequivoque",
                "perdonmeequivoque",
                "lodijemal",
            }:
                previous = parts[i - 1]
                start = norm(previous["text"])
                if (
                    len(start) >= 8
                    and drops.get(str(i - 1)) == 0
                    and previous["text"].rstrip().endswith(("...", "…", "-"))
                    and any(
                        str(n) not in drops and norm(parts[n]["text"]).startswith(start)
                        for n in range(j + 1, min(j + 4, len(parts)))
                    )
                ):
                    yield i, j, "between_retries"
                    break


def refine(parts, alternate, choices, review, db):
    drops = dict(choices["overrides"])
    edges = dict(choices["edges"])
    internal = list(choices["internal"])
    events = []
    for i, j, why in isolated_asides(parts, alternate, drops, db):
        if any(str(n) in edges or str(n) in drops for n in range(i, j + 1)) or any(
            parts[i]["a"] * 240 <= a < parts[j]["b"] * 240 for a, b in internal
        ):
            continue
        drops.update({str(n): 0 for n in range(i, j + 1)})
        events.append([i, j, why])
    for row in review:
        if row["reason"] not in ("review", "voiced_edge") or float(row["score"]) < 0.65:
            continue
        i, j, k = [int(row[t]) for t in ("unit", "first", "resume")]
        if str(i) in drops or str(i) in edges:
            continue
        part = parts[i]
        w = part["words"]
        words = [norm(t) for _, _, t in w]
        if 2 * k - j >= len(w) or not words[j]:
            continue
        old = "".join(words[j:k])
        new = "".join(words[k : 2 * k - j])
        corroborated = old + new in alternate[i]
        if not new.startswith(old):
            continue
        if row["reason"] == "voiced_edge":
            # Retain the first article when its onset is voiced but both ends are quiet.
            if not (
                corroborated
                and k == j + 1
                and j > 0
                and old in {"el", "la", "los", "las", "un", "una"}
                and w[k][0] - w[j][1] >= 14400
            ):
                continue
            a, b = [quiet_edge(db, w[n][1]) for n in (j, k)]
            if (
                a is None
                or b is None
                or not (
                    w[j][1] <= a < w[k][0]
                    and w[k][1] - 720 <= b < sum(w[k + 1][:2]) // 2 - 144
                )
            ):
                continue
            why = "keep_first_article"
        else:
            if not (row["a"] and row["b"]):
                continue
            a, b = int(row["a"]), int(row["b"])
            if (
                j == 0
                and k >= 2
                and (
                    corroborated
                    or (
                        k >= 3 and w[k][0] - w[k - 1][1] >= 4800 and new in alternate[i]
                    )
                )
            ):
                why = "prefix_retry"
            elif (
                j
                and k == j + 1
                and corroborated
                and len(old) >= 6
                and w[k][0] - w[j][1] >= 4800
                and float(row["score"]) >= 0.75
            ):
                why = "word_retry"
            else:
                continue
            if not (
                (not j or sum(w[j - 1][:2]) // 2 + 144 < a)
                and a <= sum(w[j][:2]) // 2
                and sum(w[k - 1][:2]) // 2 < b < sum(w[k][:2]) // 2 - 144
            ):
                continue
        if not (
            a < b <= part["b"] * 240 - 2400 and (not j or a >= part["a"] * 240 + 2400)
        ):
            continue
        if j:
            internal.append([a, b])
        else:
            edges[str(i)] = [b, None]
        events.append([i, i, why])
    # Both readings can miss a short false start immediately before a chain of retries.
    for i, part in enumerate(parts[:-2]):
        key = str(i)
        next_take = parts[i + 1]
        retry = norm(next_take["text"])
        if not (
            key not in drops
            and part["words"]
            and part["text"].endswith(".")
            and not part["text"].endswith("...")
            and drops.get(str(i + 1)) == 0
            and str(i + 2) not in drops
            and str(i + 2) not in edges
            and next_take["text"].endswith(("...", "…", "-"))
            and len(retry) >= 8
            and norm(parts[i + 2]["text"]).startswith(retry)
            and alternate[i].endswith(norm(part["words"][-1][2]))
        ):
            continue
        end = part["words"][-1][1]
        if not any(
            a == end and b == part["b"] * 240 and 8640 <= b - a <= 24000
            for a, b in gaps(part, db)
        ):
            continue
        # Seek up to 75 ms back from the word end, requiring sustained quiet.
        cut = quiet_edge(db, end - 720)
        if (
            cut is not None
            and abs(cut - end) <= 3600
            and sum(db[max(0, cut // 240 - 2) : cut // 240 + 3] < -36) >= 3
            and cut > sum(part["words"][-1][:2]) // 2 + 144
        ):
            edges[key] = [edges.get(key, [None, None])[0], cut]
            events.append([i, i, "untranscribed_before_retry"])
    return {
        **choices,
        "overrides": drops,
        "edges": edges,
        "internal": sorted(internal),
    }, events


@activity.track("context_repairs", "source")
def generate(source, utterances, literal, proposals, out):
    spec, transcript = read(utterances), read(literal)
    frozen = read(proposals / "frozen.json")
    choices = read(proposals / "repairs.json")
    if not (
        digest(source)
        == spec["source_sha256"]
        == frozen["source"]
        == transcript["settings"]["source_sha256"]
        and digest(utterances) == choices["utterances_sha256"]
        and digest(proposals / "repairs.json") == frozen["decisions"]
        and digest(proposals / "review.csv") == frozen["review"]
        and transcript["frames"] == spec["frames"]
        and transcript["rate"] == 48000
        and transcript["settings"]["mode"] == "verbatim"
        and choices["mode"] == "explicit"
        and frozen["source"] not in frozen["training_sources"]
    ):
        raise ValueError("Wrong transcript or stale inputs")
    parts = spec["parts"]
    alternate = [""] * len(parts)
    n = 0
    last = -1
    for item in transcript["parts"]:
        for word in item["words"]:
            center = (word["start"] + word["end"]) // 2
            if center < last or not 0 <= word["start"] < word["end"] <= spec["frames"]:
                raise ValueError("Unordered alternate ASR")
            last = center
            while (
                n + 1 < len(parts)
                and center >= (parts[n]["b"] + parts[n + 1]["a"]) * 120
            ):
                n += 1
            if (parts[n]["a"] - 20) * 240 <= center < (parts[n]["b"] + 20) * 240:
                alternate[n] += norm(word["text"])
    with sf.SoundFile(source) as f:
        db = levels(f)
    with (proposals / "review.csv").open(encoding="utf-8") as f:
        refined, events = refine(parts, alternate, choices, csv.DictReader(f), db)
    validate_choices(parts, refined, spec["frames"])
    spans = assemble(
        parts,
        db,
        {int(i): k for i, k in refined["overrides"].items()},
        refined["edges"],
        refined["internal"],
    )
    if not spans or any(
        b - a < 480 or i and a < spans[i - 1][1] for i, (a, b) in enumerate(spans)
    ):
        raise ValueError("Invalid plan")
    out.mkdir(parents=True)
    save(out / "context.json", refined)
    save(
        out / "frozen.json",
        {
            "source": frozen["source"],
            "parent": digest(proposals / "frozen.json"),
            "decisions": digest(out / "context.json"),
            "code": digest(Path(__file__)),
            "literal": digest(literal),
            "events": events,
            "status": "exploratory, pending review",
        },
    )
    print(events)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "utterances", "literal", "proposals", "out"):
        p.add_argument(field, type=Path)
    generate(**vars(p.parse_args()))
