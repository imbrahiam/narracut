"""Narrow review items to the exact audio Astra asked to cut.

A review item spans a whole utterance with context, so its cut button would remove all
of it. Astra's suggestion quotes the fragment, for example «Cortar «y le sugi…» y
empalmar…». Each quoted fragment is matched to the ASR words of the item, and the match
is accepted only when the next word restarts it, the shape of a false start. The cut
then runs from the fragment's first word to just before the restart. «Cortar la
inhalación entre «X» y «Y»» becomes the gap between those words.

    python -m narracut.studio.pinpoint PROJECT UTTERANCES [--literal WORDS.csv] [--dry-run]

Close the project in Sona first. The previous studio.json and pendientes.csv are kept
with a .antes suffix.
"""

import argparse
import csv
import json
import re
import shutil
import unicodedata
from pathlib import Path

from . import triage
from .engine import Project

STOP = re.compile(
    r"\b(conservando|conservar|enlazar|empalmar|empezar|entrar|dejar|manteniendo|respetando|sin)\b|[;.]",
    re.I,
)
ANCHOR = re.compile(r"(antes de|después de|despues de|tras|entre|con|desde|hasta|en)\s+(el |la |los |las )?$", re.I)
QUOTE = re.compile(r"«([^»]+)»")
BEFORE_RESTART = 0.03  # seconds left before the restart's onset
AFTER_WORD, BEFORE_WORD = 0.011, 0.049  # breath cut margins learnt from the editor


def norm(word):
    word = unicodedata.normalize("NFD", word.lower())
    word = "".join(c for c in word if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ]", "", word)


def tokens(text):
    return [t for t in (norm(w) for w in re.split(r"[\s…\-–]+", text)) if t]


def requests(suggestion):
    """Fragments to cut, gaps to cut ("entre «X» y «Y»") and ranges ("desde «X» hasta «Y»")."""
    match = re.search(r"\bcort\w*", suggestion, re.I)
    if not match:
        return []
    clause = suggestion[match.end():]
    found = []
    for m in re.finditer(r"desde (?:el |la )?«([^»]+)» hasta (?:el |la )?«([^»]+)»", clause, re.I):
        found.append(("range", tokens(m.group(1)), tokens(m.group(2))))
    for m in re.finditer(r"entre «([^»]+)» y «([^»]+)»", clause, re.I):
        found.append(("gap", tokens(m.group(1)), tokens(m.group(2))))
    if found:
        return found
    stop = STOP.search(clause)
    clause = clause[: stop.start()] if stop else clause
    for m in QUOTE.finditer(clause):
        if not ANCHOR.search(clause[: m.start()][-14:]):
            words = tokens(m.group(1))
            if words:
                found.append(("fragment", words, None))
    return found


def compatible(word, token):
    return bool(word) and (word.startswith(token) or token.startswith(word))


def find(words, toks, start=0):
    """Indices i where words[i:i+len(toks)] match `toks`, allowing truncated words."""
    k = len(toks)
    return [
        i for i in range(start, len(words) - k + 1)
        if all(compatible(norm(words[i + j][2]), toks[j]) for j in range(k))
    ]


def restarts(words, i, toks):
    """True when the word after the fragment begins it again."""
    j = i + len(toks)
    if j >= len(words):
        return False
    nxt = norm(words[j][2])
    first, last = toks[0], toks[-1]
    return nxt[:3] == first[:3] or (len(last) >= 2 and nxt.startswith(last[:2]))


def locate(request, words, rate):
    kind, a, b = request
    if kind == "fragment":
        for i in find(words, a):
            if restarts(words, i, a):
                end = words[i + len(a)][0] - round(BEFORE_RESTART * rate)
                return words[i][0], end
        return None
    first = find(words, a)
    if not first:
        return None
    i = first[0]
    later = find(words, b, i + len(a) if kind == "gap" else i)
    if not later:
        return None
    j = later[0]
    if kind == "gap":
        prev_end, next_start = words[j - 1][1], words[j][0]
        return prev_end + round(AFTER_WORD * rate), next_start - round(BEFORE_WORD * rate)
    k = j + len(b)
    if k >= len(words):
        return None
    return words[i][0], words[k][0] - round(BEFORE_RESTART * rate)


def kept(spans, a, b):
    return sum(max(0, min(b, y) - max(a, x)) for x, y in spans)


def plan(p, sources, results):
    """New pendientes rows per item: precise cuts where Astra's quote can be located.

    `sources` are word lists tried in order, for example the ASR words and a literal
    transcript that keeps false starts."""
    out = []
    for i, (item, verdict) in enumerate(zip(p.queue, results)):
        a, b = item[:2]
        precise = []
        if verdict and verdict["accion"] == "cortar":
            lo, hi = triage.bounds(p, i)
            windows = [[w for w in words if lo <= w[0] < hi] for words in sources]
            # Cuts Astra named by numbered words are exact already.
            precise = [tuple(map(int, c)) for c in verdict.get("precisos") or []]
            for req in [] if precise else requests(verdict.get("sugerencia", "")):
                cut = next((c for c in (locate(req, w, p.rate) for w in windows) if c), None)
                if cut and cut[1] - cut[0] >= round(0.04 * p.rate) and kept(p.spans, *cut) >= (cut[1] - cut[0]) / 2:
                    precise.append(cut)
        out.append((i, precise))
    return out


def literal_words(path):
    """Words of a literal transcript's words.csv (frames at the source rate)."""
    with Path(path).open(encoding="utf-8") as f:
        return sorted((int(r["start_frame"]), int(r["end_frame"]), r["word"]) for r in csv.DictReader(f))


def run(project, utterances, dry_run=False, literal=None):
    root = Path(project)
    p = Project(root)
    parts = json.loads(Path(utterances).read_text(encoding="utf-8"))["parts"]
    sources = [sorted((int(w[0]), int(w[1]), w[2]) for part in parts for w in part["words"])]
    if literal:
        sources.append(literal_words(literal))
    results = [triage.cached(p, i) for i in range(len(p.queue))]
    planned = plan(p, sources, results)
    narrowed = sum(1 for _, cuts in planned if cuts)
    summary = {"items": len(p.queue), "narrowed": narrowed, "cuts": sum(len(c) for _, c in planned)}
    if dry_run:
        return summary, planned
    pending = root / "pendientes.csv"
    with pending.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0])
        if "fin_original_s" not in fields:  # cascade queues mark points only
            fields.insert(fields.index("inicio_original_s") + 1, "fin_original_s")
    if len(rows) != len(p.queue):
        raise ValueError("pendientes.csv no coincide con la cola del proyecto")
    new_rows, origin = [], []
    for (i, cuts), row in zip(planned, rows):
        if not cuts:
            new_rows.append(row)
            origin.append(i)
            continue
        for a, b in cuts:
            new_rows.append({
                **row, "inicio_original_s": round(a / p.rate, 3), "fin_original_s": round(b / p.rate, 3),
                "texto": "Cortar · " + (results[i].get("sugerencia") or row["texto"]),
            })
            origin.append(i)
    checked = {tuple(p.queue[int(k)][:3]): v for k, v in p.checked.items()}
    for path in (root / "studio.json", pending):
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".antes"))
    with pending.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(new_rows)
    (root / "studio.json").unlink(missing_ok=True)  # the queue changed, so the key changes
    q = Project(root)
    q.commit(p.spans, {str(i): checked[tuple(x[:3])] for i, x in enumerate(q.queue) if tuple(x[:3]) in checked},
             p.breaths, p.reopened)
    # Carry each listening over to the narrowed items; it judged the same passage.
    for i, j in enumerate(origin):
        if results[j]:
            target = triage.file(q, i)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({**results[j], "index": i, "window": list(triage.bounds(q, i))}), encoding="utf-8")
    return summary, planned


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("utterances", type=Path)
    ap.add_argument("--literal", type=Path, help="words.csv of a literal transcript that keeps false starts")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run(args.project, args.utterances, args.dry_run, args.literal)[0]))
