"""Resolve uncertain edit decisions with local scores first and paired listening second.

Policy `cascade-v2`, measured on one development recording:

- Words the blend keeps even at a low threshold stay, and cuts that hold at a high
  threshold are applied. Neither reaches a listener.
- The band in between gets one paired listening of the most inclusive cut.
- A confident keep from that listening keeps the utterance whole.
- A confident cut whose quote is found in the transcript of the window, with a local
  score of at least 0.8, is applied with the conservative extent of threshold 0.75.
  When that extent differs from the one heard, it needs its own confident listening.
  Every automatic cut is therefore an edit the listener actually heard.
- Everything else goes to a person with a recommendation, the quote and an exact
  listening interval. Accidentally removing speech costs more than a leftover.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.learning.policy import decide, groups
from narracut.review.listen import save

VERSION = "cascade-v2"
LOW, HIGH = 0.25, 0.9
EXTENT, SUPPORT = 0.75, 0.8
QUOTE = 0.5


def band(units, p, low=LOW, high=HIGH, extent=EXTENT):
    """Utterances whose cut changes between the two thresholds.

    Returns {i: (k, p_max, k_conservative)}; k_conservative is None when the
    conservative threshold keeps the whole utterance.
    """
    lo, hi = decide(units, p, low)[0], decide(units, p, high)[0]
    mid = decide(units, p, extent)[0]
    spans = {i: (a, b) for i, a, b in groups(units)}
    out = {}
    for i, k in lo.items():
        if hi.get(i) == k:
            continue
        a, b = spans[i]
        out[i] = (k, float(p[a + k : b].max()), mid.get(i))
    return out


def requests(uncertain, verdicts, support=SUPPORT, quote=QUOTE):
    """Second listenings needed: conservative extents of confirmed, different cuts."""
    out = []
    for i, (k, peak, conservative) in sorted(uncertain.items()):
        v = verdicts.get((i, k))
        if (
            v
            and v.get("decision") == "cut"
            and v.get("certainty") == "alta"
            and v.get("quote_support", 0) >= quote
            and peak >= support
            and conservative is not None
            and conservative != k
        ):
            out.append((i, conservative))
    return out


def confident_cut(v, quote):
    return (
        bool(v)
        and v.get("decision") == "cut"
        and v.get("certainty") == "alta"
        and v.get("quote_support", 0) >= quote
    )


def resolve(decisions, uncertain, verdicts, parts, rate, support=SUPPORT, quote=QUOTE):
    """Return new decisions and the rows a person must hear.

    `verdicts` maps (i, k) to an adjudication result. Missing or failed listening
    always goes to a person.
    """
    overrides = {int(i): n for i, n in decisions["overrides"].items()}
    edges = decisions.get("edges") or {}
    internal = decisions.get("internal") or []
    resolved, human = {}, []
    for i, (k, peak, conservative) in sorted(uncertain.items()):
        words = parts[i]["words"]
        start = words[0][0] if words else parts[i]["a"] * 240
        end = words[-1][1] if words else parts[i]["b"] * 240
        touched = str(i) in edges or any(x < end and y > start for x, y in internal)
        v = verdicts.get((i, k))
        action, extent = None, k
        if v and "error" not in v and not touched:
            if v["decision"] == "keep" and v["certainty"] == "alta":
                action = "keep"
            elif confident_cut(v, quote) and peak >= support and conservative is not None:
                if conservative == k or confident_cut(verdicts.get((i, conservative)), quote):
                    action, extent = "cut", conservative
        if action == "keep":
            overrides.pop(i, None)
        elif action == "cut":
            overrides[i] = extent
        resolved[i] = action or "human"
        if action is None:
            left, right = (v or {}).get("window") or [max(0, start - 3 * rate), end + 6 * rate]
            human.append(
                {
                    "unit": i,
                    "recommendation": {"cut": "cortar", "keep": "conservar"}.get(
                        (v or {}).get("decision"), "escuchar"
                    ),
                    "certainty": (v or {}).get("certainty", ""),
                    "local_score": round(peak, 3),
                    "cut_from_word": k,
                    "start_s": round(left / rate, 3),
                    "end_s": round(right / rate, 3),
                    "cut_s": round((words[k][0] if k < len(words) else start) / rate, 3),
                    "heard": (v or {}).get("heard", ""),
                    "reason": (v or {}).get("reason", "")
                    if not touched
                    else "Empalme interior: decide a mano",
                    "text": parts[i]["text"],
                }
            )
    result = {
        **decisions,
        "overrides": {str(i): n for i, n in sorted(overrides.items())},
    }
    return result, human, resolved


def run(utterances, decisions, scores, adjudications, out, key="blend", listen=None):
    """Write resolved decisions and the human queue, or with `listen` only the
    [utterance, word] pairs that still need a listening."""
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(utterances.read_text(encoding="utf-8"))
    parts = spec["parts"]
    base = json.loads(decisions.read_text(encoding="utf-8"))
    if base["utterances_sha256"] != digest(utterances) or base["mode"] != "explicit":
        raise ValueError("Decisions belong to another transcript")
    with np.load(scores) as z:
        p = z[key]
    units = units_of(parts)
    if len(units) != len(p):
        raise ValueError("Scores do not match the transcript units")
    uncertain = band(units, p)
    verdicts = {}
    for path in adjudications:
        for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
            verdicts[(int(r["i"]), int(r["k"]))] = r
    if listen is not None:
        missing = [
            [i, k] for i, (k, _, _) in sorted(uncertain.items()) if (i, k) not in verdicts
        ] or [[i, k] for i, k in requests(uncertain, verdicts) if (i, k) not in verdicts]
        out.write_text(json.dumps(missing), encoding="utf-8")
        return {"listen": len(missing)}
    rate = 48000
    result, human, resolved = resolve(base, uncertain, verdicts, parts, rate)
    out.mkdir(parents=True)
    save(out / "decisions.json", result)
    with (out / "cascada.csv").open("x", newline="", encoding="utf-8") as f:
        fields = list(human[0]) if human else ["unit"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(human)
    # The listening queue Sona opens next to a montage, one point per case.
    with (out / "pendientes.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["unidad", "riesgo", "inicio_original_s", "posicion_montaje_s", "texto", "decision"]
        )
        for h in human:
            note = f"{h['recommendation']} {h['certainty']}".strip()
            heard = f" · Astra oyó: {h['heard']}" if h["heard"] else ""
            writer.writerow(
                [h["unit"], "cascada", h["cut_s"], "", f"{note} · {h['text']}{heard}", ""]
            )
    summary = {
        "version": VERSION,
        "thresholds": {"low": LOW, "high": HIGH, "extent": EXTENT, "support": SUPPORT, "quote": QUOTE},
        "decisions": digest(decisions),
        "scores": digest(scores),
        "adjudications": [digest(a) for a in adjudications],
        "uncertain": len(uncertain),
        "resolved": {s: sum(v == s for v in resolved.values()) for s in ("keep", "cut", "human")},
        "human_minutes": round(sum(h["end_s"] - h["start_s"] for h in human) / 60, 1),
        "scope": "Listening verdicts are evidence, not human labels. A person confirms the queue.",
    }
    save(out / "cascade.json", summary)
    return summary


def units_of(parts):
    """Same unit layout as features.npz: one row per word, or a placeholder."""
    rows = []
    for i, p in enumerate(parts):
        if p["words"]:
            rows += [[i, j, a, b] for j, (a, b, _) in enumerate(p["words"])]
        else:
            rows.append([i, 0, p["a"] * 240, p["b"] * 240])
    return np.asarray(rows, dtype=np.int64)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("utterances", type=Path)
    a.add_argument("decisions", type=Path, help="Explicit decisions of the full pipeline")
    a.add_argument("scores", type=Path, help="scores.npz of the boundary proposals")
    a.add_argument("out", type=Path)
    a.add_argument("--adjudications", type=Path, nargs="*", default=[])
    a.add_argument(
        "--listen",
        action="store_true",
        help="Write to OUT the [utterance, word] pairs to adjudicate next, then stop",
    )
    args = a.parse_args()
    print(
        json.dumps(
            run(
                args.utterances,
                args.decisions,
                args.scores,
                args.adjudications,
                args.out,
                listen=args.listen or None,
            )
        )
    )
