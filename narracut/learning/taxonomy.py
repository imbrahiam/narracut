"""Break down the disagreements between an edit plan and an aligned human reference.

Each disagreement is grouped into events (units of one kind less than 3 s apart) and
named from transcripts and timing only. The names describe where to look; they are
not editorial verdicts. Only aggregates and short examples leave this module.
"""

import argparse
import csv
import difflib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from narracut.learning.evaluate import union
from narracut.learning.policy import labels
from narracut.review.listen import save

RATE = 48000
FILLERS = {
    "mmm", "hmm", "mhm", "ah", "eh", "oh", "ok", "okay", "si", "no", "bien", "gracias",
    "hey", "hello", "uh", "um", "este", "joder", "bueno", "haha", "ja", "jaja", "aja",
    "vale", "listo", "correcto", "ay", "uy", "carajo", "wow", "uf",
}


def norm(word):
    word = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in word if c.isalnum())


def events(mask, units, gap=3 * RATE):
    out = []
    for k in np.flatnonzero(mask):
        if out and units[k, 2] - units[out[-1][-1], 3] < gap:
            out[-1].append(int(k))
        else:
            out.append([int(k)])
    return out


def similar(text, words):
    """Best fuzzy match of `text` inside a word sequence."""
    seq = " ".join(w for w in words if w)
    if not text or not seq:
        return 0.0
    n = len(text)
    # Windows of the same length and slightly longer, so short words are not diluted.
    return max(
        difflib.SequenceMatcher(None, text, seq[x : x + n + extra]).ratio()
        for x in range(0, max(1, len(seq) - n + 1), 2)
        for extra in (0, 6)
    )


def breakdown(units, parts, actual, truth):
    """Name false removals (edit drops, reference keeps) and misses (the reverse)."""
    words = []
    for i, j, _, _ in units:
        w = parts[i]["words"]
        words.append((norm(w[j][2]) if j < len(w) else "", w[j][2] if j < len(w) else ""))
    clean = [w for w, _ in words]
    by_utterance = defaultdict(list)
    for k, (i, *_) in enumerate(units):
        by_utterance[int(i)].append(k)

    def near(event, span=15 * RATE):
        a, b = units[event[0], 2] - span, units[event[-1], 3] + span
        inside = set(event)
        lo = max(0, event[0] - 200)
        hi = min(len(units), event[-1] + 200)
        return [k for k in range(lo, hi) if k not in inside and units[k, 2] >= a and units[k, 3] <= b]

    result = {}
    for name, mask in (
        ("false_removal", (actual == 1) & (truth == 0)),
        ("missed", (truth == 1) & (actual != 1)),
    ):
        kinds, units_by_kind, examples = Counter(), Counter(), defaultdict(list)
        for event in events(mask, units):
            text = " ".join(clean[k] for k in event if clean[k])
            spoken = [clean[k] for k in event if clean[k]]
            # A short word only counts as a copy when it repeats right beside the event.
            around = near(event, (3 if len(text) < 8 else 15) * RATE)
            kept_edit = [clean[k] for k in around if actual[k] == 0]
            kept_ref = [clean[k] for k in around if truth[k] == 0]
            in_edit = similar(text, kept_edit) >= 0.75
            in_ref = similar(text, kept_ref) >= 0.75
            if name == "false_removal":
                if len(spoken) <= 2 and all(len(w) <= 4 for w in spoken) and in_edit:
                    kind = "repeated_short_word_choice"
                elif in_edit and in_ref:
                    kind = "reference_keeps_both_copies"
                elif in_edit:
                    kind = "other_copy_kept"
                elif len(spoken) >= 3:
                    kind = "phrase_loss"
                else:
                    kind = "word_loss"
            else:
                i = int(units[event[0], 0])
                later = [k for k in by_utterance[i] if k > event[-1]]
                last = words[event[-1]][1].rstrip()
                if in_edit and in_ref:
                    kind = "same_content_other_copy"
                elif any(truth[k] == 0 for k in later):
                    kind = "interior_prefix"
                elif spoken and len(spoken) <= 2 and all(w in FILLERS for w in spoken):
                    kind = "interjection_or_filler"
                elif last.endswith(("...", "…")) and len(spoken) <= 4:
                    kind = "truncated_fragment"
                elif in_edit:
                    kind = "retake_kept_twice"
                elif len(spoken) >= 4:
                    kind = "aside_or_unmatched_sentence"
                else:
                    kind = "short_unmatched"
            kinds[kind] += 1
            units_by_kind[kind] += len(event)
            if len(examples[kind]) < 5:
                examples[kind].append(
                    {"source_s": round(units[event[0], 2] / RATE, 3), "words": " ".join(words[k][1] for k in event)[:80]}
                )
        result[name] = {
            "units": int(mask.sum()),
            "events": sum(kinds.values()),
            "by_kind": {k: {"units": units_by_kind[k], "events": kinds[k]} for k, _ in units_by_kind.most_common()},
            "examples": dict(examples),
        }
    return result


def run(features, utterances, plan, reference, out):
    if out.exists():
        raise FileExistsError(out)
    with np.load(features) as z:
        units = z["units"]
    parts = json.loads(utterances.read_text(encoding="utf-8"))["parts"]
    spans = union(json.loads(plan.read_text(encoding="utf-8"))["spans"])
    with (reference / "timeline.csv").open(encoding="utf-8") as f:
        ref = union(
            (int(r["source_in_frame"]), int(r["source_out_frame"])) for r in csv.DictReader(f)
        )
    report = {
        "scope": "Automatic names from transcripts and timing. Listen before treating any as an error.",
        **breakdown(units, parts, labels(units, spans), labels(units, ref)),
    }
    save(out, report)
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("features", type=Path, help="features.npz with the ASR units")
    a.add_argument("utterances", type=Path)
    a.add_argument("plan", type=Path, help="plan.json or a JSON with spans")
    a.add_argument("reference", type=Path, help="Aligned reference folder with timeline.csv")
    a.add_argument("out", type=Path)
    args = a.parse_args()
    r = run(args.features, args.utterances, args.plan, args.reference, args.out)
    for name in ("false_removal", "missed"):
        print(name, r[name]["units"], {k: v["units"] for k, v in r[name]["by_kind"].items()})
