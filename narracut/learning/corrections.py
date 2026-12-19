"""Turn a reviewed Sona project into human training labels and boundary corrections.

Labels come only from what a person changed or confirmed: restored or removed audio,
moved cut edges and queue items marked as reviewed. Automatic decisions and model
verdicts never become labels. Everything is derived from the saved state, so undo and
redo are reflected exactly.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.learning.policy import labels
from narracut.review.listen import save

EDGE = 48000  # a change touching a proposed edge and shorter than 1 s moves that edge
DISMISSED = "Descartado"  # queue items closed in bulk when the edit was finished


def differences(base, current):
    """Yield (a, b, action): 'cut' where only base keeps audio, 'restore' where only current does."""
    edges = {}
    for spans, sign in ((base, 1), (current, -1)):
        for a, b in spans:
            edges[a] = edges.get(a, 0) + sign
            edges[b] = edges.get(b, 0) - sign
    prev = level = 0
    for x in sorted(edges):
        if level:
            yield prev, x, "cut" if level > 0 else "restore"
        level += edges[x]
        prev = x


def classify(a, b, action, base):
    """Name the correction relative to the proposed spans."""
    starts = {x for x, _ in base}
    ends = {y for _, y in base}
    short = b - a < EDGE
    if action == "cut":
        if short and a in starts and b not in ends:
            return "start_later"
        if short and b in ends and a not in starts:
            return "end_earlier"
        return "remove"
    if short and a in ends and b not in starts:
        return "end_later"
    if short and b in starts and a not in ends:
        return "start_earlier"
    return "restore"


def collect(base, spans, checked, units):
    """Return unit labels (0 keep, 1 cut, -1 unknown) and the list of corrections."""
    corrections = []
    touched = []
    for a, b, action in differences(base, spans):
        corrections.append({"a": int(a), "b": int(b), "kind": classify(a, b, action, base)})
        touched.append((a, b))
    for index, value in checked.items():
        a, b, verdict = value
        if verdict == DISMISSED:
            continue  # closed without anyone listening: no label
        if b <= a:
            a, b = a - EDGE // 2, a + EDGE // 2
        corrections.append({"a": int(a), "b": int(b), "kind": "confirm", "queue": int(index), "label": verdict})
        touched.append((max(0, a), b))
    result = np.full(len(units), -1, dtype=np.int64)
    if touched:
        merged = []
        for a, b in sorted(touched):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        inside = labels(units, merged) == 0
        state = labels(units, spans)
        known = inside & (state >= 0)
        result[known] = state[known]
    return result, corrections


def run(project, units_path, out):
    project = Path(project)
    if project.is_file():
        # studio.json, or a .ncut copy saved with "Guardar como", which keeps the
        # montage folder in `origin` and stops updating studio.json.
        session = project
        studio = json.loads(session.read_text(encoding="utf-8"))
        if "exported" in studio and project.parent.name == "entrenamiento":
            # A montage Sona kept when it was exported, from this or another machine.
            root = project.parent.parent
        else:
            root = Path(studio["origin"])
            root = root.parent if root.name == "draft" else root
    else:
        root = project
        session = root / "studio.json"
        studio = json.loads(session.read_text(encoding="utf-8"))
    draft = root / "draft" if (root / "draft").is_dir() else root
    plan = json.loads((draft / "plan.json").read_text(encoding="utf-8"))
    base = [tuple(s) for s in plan["spans"]]
    from narracut.studio import collab

    # An exported snapshot is that version of the montage, not today's shared state.
    shared = None if "exported" in studio else collab.load(root, studio.get("key"), base)
    if shared is not None:
        # Several people edited it: their merged history is the montage.
        studio = {**studio, "spans": shared["spans"], "checked": shared["checked"],
                  "astra": shared["astra"], "breaths": shared["breaths"]}
    # Cuts applied by a tool (breath_cuts in automatico.json, Astra's own cuts in the
    # session) belong to the starting point, not to the person: only differences from
    # base plus these cuts count as human edits.
    from narracut.studio.engine import modify

    machine = root / "automatico.json"
    cuts = json.loads(machine.read_text(encoding="utf-8"))["cuts"] if machine.exists() else []
    cuts += [c for v in studio.get("astra", {}).values() for c in v]
    for c in cuts:  # a third element marks a machine restore
        base = modify(base, int(c[0]), int(c[1]), len(c) > 2 and bool(c[2]))
    spans = [tuple(s) for s in studio["spans"]]
    with np.load(units_path) as z:
        units = z["units"]
    unit, corrections = collect(base, spans, studio.get("checked", {}), units)
    if out.exists():
        raise FileExistsError(out)
    np.save(out.with_suffix(".npy"), unit)
    summary = {
        "source": plan["source_sha256"],
        "plan": digest(draft / "plan.json"),
        "decisions": plan.get("decisions_sha256"),
        "studio": digest(session),
        "units": digest(units_path),
        "corrections": corrections,
        "softened_breaths": studio.get("breaths", []),
        "counts": {
            "keep": int(np.sum(unit == 0)),
            "cut": int(np.sum(unit == 1)),
            "unknown": int(np.sum(unit < 0)),
        },
        "scope": "Only human edits and confirmations. Model verdicts are excluded.",
    }
    save(out, summary)
    return summary


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("project", type=Path,
                   help="Sona project folder, its studio.json, a .ncut session or a snapshot in entrenamiento/")
    a.add_argument("units", type=Path, help="features.npz of the same recording")
    a.add_argument("out", type=Path)
    args = a.parse_args()
    print(json.dumps(run(args.project, args.units, args.out)["counts"]))
