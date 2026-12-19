"""Collaborative editing: several people edit one montage at the same time.

Each person appends their changes to their own log, colaboracion/<autor>.jsonl, inside a
folder they all share (iCloud Drive, Dropbox, Syncthing or a network drive). No file is
written by two people, so the sync service never sees a conflict. Every Sona reads all
logs and replays them in one deterministic order (Lamport clock, author, sequence), so
everyone converges on the same montage, like a git history that merges itself.

Nothing is ever deleted. Undo appends a revert of your last change; a revert of a revert
brings the change back. Going back to a version appends one change that restores it, so
that step can be undone too. Edits two people made without having seen each other's,
on overlapping audio, are reported as conflicts: the later one in the order wins and
either can be reverted.
"""

import getpass
import json
import os
import re
import socket
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from .engine import modify

FOLDER = "colaboracion"
NAME = Path.home() / ".narracut" / "studio" / "autor.json"


def machine_name():
    """This computer's name: it tells devices apart for presence, never people."""
    host = socket.gethostname().split(".")[0].strip()
    try:
        return clean(host)
    except ValueError:
        return getpass.getuser()


def author_name():
    try:
        return json.loads(NAME.read_text(encoding="utf-8"))["name"]
    except (OSError, ValueError, KeyError):
        # The account name, not the computer's: the same person on a second
        # machine must not become a second collaborator (save_name fixes it).
        try:
            return clean(getpass.getuser())
        except ValueError:
            return machine_name()


def save_name(name):
    name = clean(name)
    NAME.parent.mkdir(parents=True, exist_ok=True)
    NAME.write_text(json.dumps({"name": name}), encoding="utf-8")
    return name


def clean(name):
    name = re.sub(r"[^\w .-]", "", str(name), flags=re.UNICODE).strip(" .")[:40]
    if not name:
        raise ValueError("Escribe tu nombre para colaborar.")
    return name


def same(a, b):
    """People are names, and a name is the same person whatever its case:
    "Brahiam" saved on one machine and "brahiam" in the split are one person."""
    return bool(a) and bool(b) and a.casefold() == b.casefold()


def slug(name):
    return re.sub(r"[^\w.-]", "_", name, flags=re.UNICODE)


def order(c):
    return (c["clock"], c["author"], c["seq"])


def empty(base):
    return {"spans": list(base), "checked": {}, "breaths": [], "reopened": set(), "astra": {}}


def copy_state(state):
    return {
        "spans": list(state["spans"]),
        "checked": dict(state["checked"]),
        "breaths": list(state["breaths"]),
        "reopened": set(state["reopened"]),
        "astra": dict(state["astra"]),
    }


def apply(state, op):
    kind = op[0]
    if kind == "keep":
        state["spans"] = modify(state["spans"], op[1], op[2], op[3])
    elif kind == "breath":
        state["breaths"] = modify(state["breaths"], op[1], op[2], op[3])
    elif kind == "check":
        if op[2] is None:
            state["checked"].pop(op[1], None)
        else:
            state["checked"][op[1]] = op[2]
    elif kind == "reopen":
        (state["reopened"].add if op[2] else state["reopened"].discard)(op[1])
    elif kind == "astra":
        state["astra"][op[1]] = [tuple(c) for c in op[2]]
    else:
        raise ValueError(f"Operación desconocida {kind}")


def ranges(old, new):
    """(a, b, kept_in_new) where two interval lists differ."""
    edges = {}
    for spans, sign in ((old, 1), (new, -1)):
        for a, b in spans:
            edges[a] = edges.get(a, 0) + sign
            edges[b] = edges.get(b, 0) - sign
    prev = level = 0
    for x in sorted(edges):
        if level:
            yield prev, x, level < 0
        level += edges[x]
        prev = x


def diff(old, new):
    """Operations that turn state `old` into `new`."""
    ops = [["keep", a, b, keep] for a, b, keep in ranges(old["spans"], new["spans"])]
    ops += [["breath", a, b, on] for a, b, on in ranges(old["breaths"], new["breaths"])]
    for k in sorted(set(old["checked"]) | set(new["checked"])):
        if old["checked"].get(k) != new["checked"].get(k):
            ops.append(["check", k, new["checked"].get(k)])
    for m in sorted(set(old["reopened"]) ^ set(new["reopened"])):
        ops.append(["reopen", m, m in new["reopened"]])
    for k in sorted(new["astra"]):
        if [list(c) for c in old["astra"].get(k, [])] != [list(c) for c in new["astra"][k]]:
            ops.append(["astra", k, [list(c) for c in new["astra"][k]]])
    return ops


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def describe(ops, rate):
    """A short Spanish label for the history."""
    if not ops:
        return "Sin cambios"
    words = {"keep": ("Recuperó", "Cortó"), "breath": ("Suavizó respiración", "Quitó suavizado")}
    first = ops[0]
    if first[0] in words:
        verb = words[first[0]][0 if first[3] else 1]
        lo, hi = min(o[1] for o in ops if o[0] == first[0]), max(o[2] for o in ops if o[0] == first[0])
        text = f"{verb} {clock(lo / rate)} ({(hi - lo) / rate:.1f} s)"
    elif first[0] == "check":
        text = "Confirmó revisión" if first[2] is not None else "Reabrió revisión"
    elif first[0] == "reopen":
        text = "Reabrió revisión"
    else:
        text = "Astra cortó"
    return text + (f" y {len(ops) - 1} más" if len(ops) > 1 else "")


def touched(c):
    """Audio intervals and review keys a change touches, for conflict detection."""
    spans = [(o[1], o[2]) for o in c["ops"] if o[0] in ("keep", "breath")]
    keys = {o[1] for o in c["ops"] if o[0] == "check"}
    return spans, keys


class Log:
    """All collaborators' changes for one project, read incrementally from the folder."""

    def __init__(self, folder, author, key):
        self.folder, self.author, self.key = Path(folder), clean(author), key
        self.changes = {}
        self.offsets = {}
        self.skipped = 0  # malformed lines or lines of another project

    def path(self, author=None):
        return self.folder / f"{slug(author or self.author)}.jsonl"

    def read(self):
        """New changes from every log since the last read, oldest first."""
        found = []
        if not self.folder.is_dir():
            return found
        for path in sorted(self.folder.glob("*.jsonl")):
            start = self.offsets.get(path, 0)
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    data = f.read()
            except OSError:
                continue
            end = data.rfind(b"\n") + 1  # a line still being synced is read next time
            for line in data[:end].splitlines():
                try:
                    c = json.loads(line)
                    valid = c["key"] == self.key and isinstance(c["ops"], list)
                    cid = c["id"]
                except (ValueError, KeyError, TypeError):
                    self.skipped += 1
                    continue
                if not valid:
                    self.skipped += 1
                elif cid not in self.changes:
                    self.changes[cid] = c
                    found.append(c)
            self.offsets[path] = start + end
        return sorted(found, key=order)

    def append(self, ops, label, revert=None):
        mine = [c["seq"] for c in self.changes.values() if c["author"] == self.author]
        seq = max(mine, default=0) + 1
        seen = {}
        for c in self.changes.values():
            seen[c["author"]] = max(seen.get(c["author"], 0), c["seq"])
        change = {
            "id": f"{slug(self.author)}-{seq}",
            "key": self.key,
            "author": self.author,
            "seq": seq,
            "clock": max((c["clock"] for c in self.changes.values()), default=0) + 1,
            "seen": seen,
            "time": round(time.time(), 3),
            "label": label,
            "ops": ops,
        }
        if revert:
            change["revert"] = revert
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.path()
        line = (json.dumps(change, ensure_ascii=False) + "\n").encode("utf-8")
        with path.open("ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.offsets[path] = self.offsets.get(path, 0) + len(line)
        self.changes[change["id"]] = change
        return change

    def ordered(self, upto=None):
        changes = self.changes.values()
        if upto:
            x = self.changes[upto]
            changes = [c for c in changes if c is x or x["seen"].get(c["author"], 0) >= c["seq"]]
        return sorted(changes, key=order)

    def active(self, changes):
        """Ids whose effect counts: a change is undone by an effective revert of it."""
        reverts = {}
        for c in changes:
            if c.get("revert"):
                reverts.setdefault(c["revert"], []).append(c["id"])
        memo = {}

        def effective(cid):
            if cid not in memo:
                memo[cid] = True  # cycles cannot occur: a revert names an older change
                memo[cid] = not any(effective(r) for r in reverts.get(cid, ()))
            return memo[cid]

        return {c["id"] for c in changes if effective(c["id"])}

    STEP = 200  # changes between cached states

    def state(self, base, upto=None):
        changes = self.ordered(upto)
        live = self.active(changes)
        ids = [c["id"] for c in changes]
        # Replay from the latest cached state whose past is unchanged: same changes in
        # the same order before it, none of them newly undone or redone.
        marks = [] if upto else getattr(self, "_marks", [])
        marks = [m for m in marks if m["base"] == base and m["count"] <= len(ids)]
        start, state = 0, None
        for m in reversed(marks):
            n = m["count"]
            if ids[:n] == m["ids"] and (live & m["set"]) == m["live"]:
                start, state = n, copy_state(m["state"])
                break
        kept = [m for m in marks if m["count"] <= start]
        if state is None:
            state = empty(base)
        for k in range(start, len(changes)):
            c = changes[k]
            if c["id"] in live:
                for op in c["ops"]:
                    apply(state, op)
            if not upto and ((k + 1) % self.STEP == 0 or k + 1 == len(changes)):
                head = set(ids[: k + 1])
                kept.append({"base": base, "count": k + 1, "ids": ids[: k + 1], "set": head,
                             "live": live & head, "state": copy_state(state)})
        if not upto:
            # Keep periodic states plus the latest one.
            self._marks = [m for m in kept if m["count"] % self.STEP == 0 or m is kept[-1]]
        return state

    def concurrent(self, x, y):
        return not (
            y["seen"].get(x["author"], 0) >= x["seq"] or x["seen"].get(y["author"], 0) >= y["seq"]
        )

    def conflicts(self):
        """Pairs of concurrent changes by different people on overlapping audio or reviews."""
        changes = [c for c in self.ordered() if not c.get("revert")]
        marks = [touched(c) for c in changes]
        out = []
        for k, x in enumerate(changes):
            sx, kx = marks[k]
            for m, y in enumerate(changes[k + 1:], k + 1):
                if y["author"] == x["author"] or not self.concurrent(x, y):
                    continue
                sy, ky = marks[m]
                if kx & ky or any(a < d and c < b for a, b in sx for c, d in sy):
                    out.append((x["id"], y["id"]))
        return out

    def people(self):
        out = {}
        for c in self.changes.values():
            p = out.setdefault(c["author"].casefold(), {"name": c["author"], "changes": 0, "time": 0})
            p["changes"] += 1
            p["time"] = max(p["time"], c["time"])
        return sorted(out.values(), key=lambda p: -p["time"])

    def roster(self):
        """Everyone who has edited, in the order they first did — the same list on
        every machine, so territory number i means the same person everywhere.
        Only humans get a territory: a machine author's changes (should one ever
        appear in a log) travel like anyone's but never take a share."""
        out, order = {}, []
        for c in self.ordered():
            if c["author"].strip().lower() in ("astra", "sona"):
                continue
            key = c["author"].casefold()
            p = out.setdefault(
                key, {"name": c["author"], "changes": 0, "time": 0, "first": c["time"]}
            )
            if p["changes"] == 0:
                order.append(key)
            p["changes"] += 1
            p["time"] = max(p["time"], c["time"])
        return [out[name] for name in order]


SPLIT = "reparto.json"


def read_split(folder):
    """The agreed split of the raw audio, the same file on every machine:
    {"start": frame, "people": [names in order]}. None if nobody fixed one."""
    try:
        data = json.loads((Path(folder) / SPLIT).read_text(encoding="utf-8"))
        start, people = int(data.get("start", 0)), [clean(n) for n in data["people"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {"start": max(0, start), "people": people} if people else None


def write_split(folder, start, people):
    """Fix who takes which part: from `start` to the end, in equal slices, in this order."""
    data = {"start": int(start), "people": [clean(n) for n in people]}
    path = Path(folder) / SPLIT
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return data


PRESENCE_SUFFIX = ".presence.json"
PRESENCE_MAX_AGE = 30  # seconds without a heartbeat before a listening line goes away


def device_name():
    """This machine's name. Presence is per device: the same person continuing on
    a desktop publishes from there without overwriting the Mac's file, and the
    territory split counts people (author names), never machines or addresses."""
    return machine_name()


def presence_path(folder, author, device=None):
    return Path(folder) / f"{slug(author)}.{slug(device or device_name())}{PRESENCE_SUFFIX}"


def write_presence(folder, author, key, pos, playing, sel=(), device=None):
    """Publish where this person is listening, from this device. Only this device
    writes its file: the sync never sees two writers on one file, and the
    temp-and-replace write means a reader mid-sync never sees half a line."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    device = device or device_name()
    data = {
        "author": author,
        "device": device,
        "key": key,
        "pos": pos,
        "playing": bool(playing),
        "sel": [int(sel[0]), int(sel[1])] if len(sel) == 2 else None,
        "time": round(time.time(), 3),
    }
    with NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(f.name, presence_path(folder, author, device))
    return data


def read_presence(folder, key, exclude=None, exclude_device=None, max_age=PRESENCE_MAX_AGE, now=None):
    """Fresh listening lines of other devices, name first. Excluding by author and
    device hides only this machine's own line: the same person's other device
    still shows, so he can see where he left off."""
    now = time.time() if now is None else now
    out = []
    for path in sorted(Path(folder).glob(f"*{PRESENCE_SUFFIX}")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            author, pos, stamp = data["author"], data["pos"], data["time"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        device = data.get("device") or ""
        if (
            data.get("key") != key
            or (same(author, exclude) and (exclude_device is None or device == exclude_device))
            or pos is None
            or type(pos) is not int
            or now - stamp > max_age
        ):
            continue
        sel = data.get("sel")
        out.append(
            {
                "author": author,
                "device": device,
                "pos": pos,
                "playing": bool(data.get("playing")),
                "sel": sel if isinstance(sel, list) and len(sel) == 2 else None,
                "time": stamp,
            }
        )
    return out


def load(root, key, base, author=None):
    """The merged state of a shared project folder, or None if it has no collaboration."""
    folder = Path(root) / FOLDER
    if not folder.is_dir():
        return None
    log = Log(folder, author or "lector", key)
    log.read()
    return log.state(base) if log.changes else None
