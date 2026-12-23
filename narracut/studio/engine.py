"""Half-open source intervals. Playback and export share one renderer."""

import csv
import hashlib
import json
import os
from bisect import bisect_left, bisect_right
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)


def modify(spans, a, b, keep):
    """Keep (restore) or cut [a, b) in sorted, non-overlapping spans. Only the spans
    that touch the interval are rebuilt, found by binary search: replaying a long
    shared history no longer walks the whole montage once per edit."""
    if a >= b:
        raise ValueError("Selecciona un intervalo en la onda.")
    spans = list(spans)
    if keep:
        # Spans touching [a, b] merge with it, ends included.
        lo = bisect_left(spans, a, key=lambda s: s[1])
        hi = bisect_right(spans, b, key=lambda s: s[0])
        if lo < hi:
            a, b = min(a, spans[lo][0]), max(b, spans[hi - 1][1])
        return [*spans[:lo], (a, b), *spans[hi:]]
    lo = bisect_right(spans, a, key=lambda s: s[1])
    hi = bisect_left(spans, b, key=lambda s: s[0])
    pieces = []
    for x, y in spans[lo:hi]:
        if x < a:
            pieces.append((x, a))
        if y > b:
            pieces.append((b, y))
    return [*spans[:lo], *pieces, *spans[hi:]]


def duration(spans, t):
    return sum(max(0, min(y, t) - x) for x, y in spans)


def territories(total, names, start=0):
    """Divide what is left of the raw audio, from `start` to the end, into one
    equal portion per person. `start` is the furthest point anyone has covered —
    the end of the last confirmed fragment or the furthest listening position —
    so the first slice begins where the work actually stands, and editing itself
    never moves a boundary."""
    n = max(1, len(names))
    start = max(0, min(total, start))
    bounds = [start + round((total - start) * i / n) for i in range(n + 1)]
    return [
        {"author": name, "a": bounds[i], "b": bounds[i + 1]}
        for i, name in enumerate(names)
    ]


def kept_between(spans, a, b):
    """Kept samples inside [a, b) in O(log n): the whole-list sum made every
    signature, suggestion and learning check scan every span of a heavy montage."""
    if b <= a or not spans:
        return 0
    i = bisect_right(spans, (a, float("inf"))) - 1
    if i < 0:
        i = 0
    total = 0
    while i < len(spans) and spans[i][0] < b:
        total += max(0, min(spans[i][1], b) - max(spans[i][0], a))
        i += 1
    return total


def soften(data, start, rate, breaths):
    """Lower isolated inhales 24 dB with 15 ms cosine ramps in source time."""
    for a, b in breaths:
        if b <= start:
            continue
        if a >= start + len(data):
            break
        l, r = max(start, a), min(start + len(data), b)
        pos = np.arange(l, r)
        ramp = min(round(rate * 0.015), (b - a - 1) / 2)
        phase = np.minimum(1, np.minimum(pos - a, b - 1 - pos) / max(ramp, 1))
        gain = 1 - (1 - 10 ** (-24 / 20)) * (1 - np.cos(np.pi * phase)) / 2
        data[l - start : r - start] *= gain[:, None]


def joined(spans):
    """Merge spans that touch: they play as one, so no fade belongs between them."""
    out = []
    for a, b in spans:
        if out and a == out[-1][1]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def blocks(source, spans, left, right, size=32768, breaths=()):
    with sf.SoundFile(source) as f:
        fade = max(2, round(0.003 * f.samplerate))
        for a, b in joined(spans):
            start, end = max(a, left), min(b, right)
            if start >= end:
                continue
            f.seek(start)
            for i in range(start, end, size):
                n = min(size, end - i)
                data = f.read(n, always_2d=True, dtype="float32")
                if len(data) != n:
                    raise OSError("Fuente incompleta")
                if a and i - a < fade:
                    data *= np.minimum(
                        1, np.arange(i - a, i - a + n) / max(1, min(fade, b - a) - 1)
                    )[:, None]
                if b < f.frames and b - i - n < fade:
                    data *= np.minimum(
                        1, np.arange(b - i - 1, b - i - n - 1, -1) / (fade - 1)
                    )[:, None]
                if breaths:
                    soften(data, i, f.samplerate, breaths)
                yield i, data


def export(source, spans, left, right, path, progress=lambda p: None, breaths=()):
    info = sf.info(source)
    frames = duration(spans, right) - duration(spans, left)
    if not frames:
        raise ValueError("El montaje está vacío en este intervalo.")
    fmt = (
        "FLAC"
        if path.suffix.lower() == ".flac"
        else ("RF64" if frames * info.channels * 3 >= 2**32 - 128 else "WAV")
    )
    done = 0
    mp3 = path.suffix.lower() == ".mp3"
    out = (
        sf.SoundFile(
            path,
            "x",
            info.samplerate,
            info.channels,
            format="MP3",
            compression_level=0.7,
        )
        if mp3
        else sf.SoundFile(
            path, "x", info.samplerate, info.channels, format=fmt, subtype="PCM_24"
        )
    )
    try:
        with out:
            for _, data in blocks(source, spans, left, right, 262144, breaths):
                out.write(data)
                done += len(data)
                progress(int(done * 100 / frames))
        if sf.info(path).frames != frames:
            raise OSError("Duración exportada incorrecta")
    except Exception:
        path.unlink(missing_ok=True)
        raise


def alerts(root, spans, rate, total):
    proposals = {
        (r["unit"], r["reason"], int(r["a"])): int(r["b"])
        for r in rows(root.parent / "proposed/review.csv")
        if r["a"] and r["b"]
    }
    result = []
    if (root / "estado.json").exists():
        for note in read(root / "estado.json").get("editorial_review", []):
            pos = round(note["seconds"] * rate)
            for x, y in spans:
                if pos < y - x:
                    result.append((x + pos, x + pos, "editorial", note["note"]))
                    break
                pos -= y - x
    for r in rows(root / "pendientes.csv"):
        a = round(float(r["inicio_original_s"]) * rate)
        key = r["unidad"], r["riesgo"], a
        # An explicit end makes the item an interval, so confirming it labels the audio.
        end = r.get("fin_original_s")
        b = round(float(end) * rate) if end else proposals.get(key, a)
        if not 0 <= a <= b <= total:
            raise ValueError(f"Alerta fuera de rango {key}")
        result.append(
            (
                a,
                b,
                r["riesgo"],
                (f"#{r['unidad']}  " if r["unidad"] else "") + (r["texto"] or "Sin transcripción"),
            )
        )
    return result


HEARD = ".escuchas"  # colaboracion/<author>.<device>.escuchas: what Astra heard and doubted


def doubts(root, key):
    """Reviews Astra added after hearing the whole recording, oldest first. They come after
    the project's own queue and are not part of its key, so adding one keeps everybody's
    history, sessions and review numbers valid."""
    found = {}
    folder = root / "colaboracion"
    for path in sorted(folder.glob(f"*{HEARD}")) if folder.is_dir() else ():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if '"doubt"' not in line:
                continue
            try:
                row = json.loads(line)
                a, b, reason, text = row["doubt"]
                if row["key"] == key:
                    found.setdefault((int(a), int(b), str(reason)), (float(row["at"]), path.name, n, str(text)))
            except (ValueError, KeyError, TypeError):
                continue  # a line still being synced, or another project's
    return [(*k, v[3]) for k, v in sorted(found.items(), key=lambda x: x[1][:3])]


def source_revision(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


DIGESTS = Path.home() / ".narracut" / "studio" / "digests.json"


@lru_cache(maxsize=12)
def verified_digest(path, revision):
    """SHA-256 of the raw, remembered on disk while the file keeps the same device,
    inode, size and times: reopening a multi-GB raw no longer reads it whole."""
    import narracut

    key = str(Path(path).resolve())
    try:
        known = json.loads(DIGESTS.read_text(encoding="utf-8")).get(key)
    except (OSError, ValueError):
        known = None
    if known and tuple(known[0]) == tuple(revision):
        return known[1]
    digest = narracut.digest(path)
    if source_revision(path) != revision:
        raise ValueError("El audio cambió durante la verificación.")
    if revision[2] < 64 * 2**20:
        return digest  # small files hash in an instant: nothing worth remembering
    try:
        DIGESTS.parent.mkdir(parents=True, exist_ok=True)
        try:
            table = json.loads(DIGESTS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            table = {}
        table[key] = [list(revision), digest]
        tmp = DIGESTS.with_suffix(".tmp")
        tmp.write_text(json.dumps(table), encoding="utf-8")
        tmp.replace(DIGESTS)
    except OSError:
        pass  # only a speed-up
    return digest


class Project:
    def __init__(self, path, relink=None, session=None):
        path = Path(path).resolve()
        if path.name in ("plan.json", "raw.json", "pendientes.csv"):
            path = path.parent
        if path.is_dir():
            draft = path / "draft" if (path / "draft").is_dir() else path
            root = draft.parent if draft.name == "draft" else draft
            raw = read(draft / "raw.json")
            self.sha = raw["source_sha256"]
            plan = read(draft / "plan.json")
            self.source = Path(raw["source"])
            self.relinked = False
            if not self.source.exists():
                # A raw located earlier is remembered in the session file.
                saved = Path(session) if session is not None else root / "studio.json"
                try:
                    known = Path(read(saved).get("source", ""))
                except (OSError, ValueError):
                    known = None
                if known and known.is_file():
                    self.source = known
                elif relink:
                    chosen = relink()
                    if not chosen:
                        raise ValueError("Localiza el crudo para abrir el montaje.")
                    self.source, self.relinked = Path(chosen), True
            if raw["source_sha256"] != plan["source_sha256"]:
                raise ValueError("Plan de otra fuente")
            self.file = root / "studio.json"
            self.base = [tuple(p) for p in plan["spans"]]
        else:
            self.source = path
            self.relinked = False
            self.file = path.with_suffix(path.suffix + ".studio.json")
        self.origin = str(path)
        if session is not None:
            self.file = Path(session)
        info = sf.info(self.source)
        self.rate, self.total = info.samplerate, info.frames
        if info.channels not in (1, 2) or not self.total:
            raise ValueError("Se requiere audio mono o estéreo.")
        if path.is_dir():
            if sum(y - x for x, y in self.base) != raw["frames"]:
                raise ValueError("Montaje incompleto")
            self.queue = alerts(root, self.base, self.rate, self.total)
        else:
            self.base = [(0, self.total)]
            self.queue = []
        self.manual = not path.is_dir()
        self.scanned = False  # a manual project's acoustic scan ran, even if it found nothing
        self.validate(self.base)
        stat = self.source.stat()
        if (
            path.is_dir()
            and verified_digest(self.source, source_revision(self.source))
            != raw["source_sha256"]
        ):
            raise ValueError("La huella del crudo no coincide.")
        def identity(content):
            return hashlib.sha256(
                str(
                    (stat.st_size, self.total, self.rate, content, self.base, self.queue)
                ).encode()
            ).hexdigest()

        if path.is_dir():
            self.key = identity(raw["source_sha256"])
        else:
            # Content, not modification time, so a copy or a sync keeps the project.
            # Projects saved by older versions keep their time-based key.
            self.key = identity(verified_digest(self.source, source_revision(self.source)))
            legacy = identity(stat.st_mtime_ns)
            if self.file.exists() and read(self.file).get("key") == legacy:
                self.key = legacy
        if path.is_dir():
            self.queue = [*self.queue, *doubts(root, self.key)]
        self.spans = self.base
        self.checked = {}
        self.breaths = []
        # Verdict signatures a person sent back to review despite Astra. A signature
        # covers the clip's audio, so a changed clip drops its mark.
        self.reopened = frozenset()
        # Cuts Astra applied on its own, by review index. They stay recorded after an
        # undo so that a person's restore counts as a correction of the machine.
        self.astra = {}
        self.collab = None  # a collab.Log when several people edit this montage
        self.collab_undo, self.collab_redo = [], []
        self.undo = []
        self.redo = []
        self.version = self.file.stat().st_mtime_ns if self.file.exists() else None
        if self.file.exists():
            data = read(self.file)
            if data["key"] != self.key:
                raise ValueError(
                    "Cambió la fuente, el plan o la cola. Conserva una copia de studio.json y muévelo antes de continuar."
                )
            self.spans = [tuple(p) for p in data["spans"]]
            self.validate(self.spans)
            self.checked = data["checked"]
            self.breaths = [tuple(v) for v in data.get("breaths", [])]
            self.validate(self.breaths)
            self.reopened = frozenset(data.get("reopened", []))
            self.astra = {k: [tuple(c) for c in v] for k, v in data.get("astra", {}).items()}
            if self.manual:
                self.queue = data.get("acoustic", [])
                self.scanned = bool(data.get("scanned", self.queue))

    def validate(self, spans):
        prev = 0
        for x, y in spans:
            if not prev <= x < y <= self.total:
                raise ValueError("Intervalos inválidos")
            prev = y

    def snapshot(self):
        return self.spans, self.checked, self.breaths, self.reopened

    def state(self):
        return {
            "spans": list(self.spans),
            "checked": dict(self.checked),
            "breaths": list(self.breaths),
            "reopened": set(self.reopened),
            "astra": dict(self.astra),
        }

    def commit(self, spans, checked, breaths=None, reopened=None, astra=None):
        if breaths is None:
            breaths = self.breaths
        if reopened is None:
            reopened = self.reopened
        if astra is None:
            astra = self.astra
        self.validate(breaths)
        self.validate(spans)
        if self.collab is not None:
            from . import collab

            new = {"spans": spans, "checked": checked, "breaths": breaths,
                   "reopened": set(reopened), "astra": astra}
            ops = collab.diff(self.state(), new)
            if ops:
                change = self.collab.append(ops, collab.describe(ops, self.rate))
                self.collab_undo.append(change["id"])
                self.collab_redo.clear()
            self.adopt()
            return
        self.write(spans, checked, breaths, reopened, astra)

    def write(self, spans, checked, breaths, reopened, astra):
        if (
            self.file.stat().st_mtime_ns if self.file.exists() else None
        ) != self.version:
            raise ValueError("Otra ventana cambió el proyecto. Vuelve a abrirlo.")
        data = {
            "origin": self.origin,
            "key": self.key,
            "source": str(self.source),
            "spans": spans,
            "breaths": breaths,
            "checked": checked,
            "reopened": sorted(reopened),
        }
        if astra:
            data["astra"] = astra
        if self.manual:
            data["acoustic"] = self.queue
            data["scanned"] = self.scanned
        with NamedTemporaryFile("w", dir=self.file.parent, delete=False, encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(f.name, self.file)
        self.version = self.file.stat().st_mtime_ns
        self.spans, self.checked, self.breaths = spans, checked, breaths
        self.reopened = frozenset(reopened)
        self.astra = astra

    def attach(self, log):
        """Edit together: replay everyone's changes and record ours in `log`.

        The first person shares their current state as the opening change. This
        person's view of the merged state is cached in their own file in the folder."""
        from . import collab

        log.folder.mkdir(parents=True, exist_ok=True)
        log.read()
        self.collab = log
        own = log.folder / f"{collab.slug(log.author)}.studio.json"
        if self.file != own:
            self.file = own
            self.version = own.stat().st_mtime_ns if own.exists() else None
        if not log.changes:
            ops = collab.diff(collab.empty(self.base), self.state())
            if ops:
                log.append(ops, "Estado inicial")
        self.adopt()

    def adopt(self):
        """Take the merged state of every collaborator's log."""
        state = self.collab.state(self.base)
        self.version = self.file.stat().st_mtime_ns if self.file.exists() else None
        self.write(state["spans"], state["checked"], state["breaths"], state["reopened"], state["astra"])

    def merge(self):
        """Read other people's new changes. Returns them, oldest first."""
        if self.collab is None:
            return []
        found = [c for c in self.collab.read() if c["author"] != self.collab.author]
        if found:
            self.adopt()
        return found

    def revert(self, change_id, label=None):
        """Undo one change, anyone's, by appending its revert."""
        c = self.collab.changes.get(change_id)
        if c is None:
            raise ValueError("Ese cambio ya no está en el historial.")
        made = self.collab.append([], label or "Deshizo · " + c["label"], revert=change_id)
        self.adopt()
        return made

    def restore(self, change_id):
        """Go back to the montage as it was right after a change, as one new change."""
        from . import collab

        if change_id not in self.collab.changes:
            raise ValueError("Ese cambio ya no está en el historial.")
        ops = collab.diff(self.state(), self.collab.state(self.base, upto=change_id))
        if not ops:
            return None
        made = self.collab.append(ops, "Volvió a · " + self.collab.changes[change_id]["label"])
        self.collab_undo.append(made["id"])
        self.collab_redo.clear()
        self.adopt()
        return made

    def change(self, a, b, keep=None, index=None):
        if not 0 <= a <= b <= self.total:
            raise ValueError("Revisa el inicio y el fin.")
        old = self.snapshot()
        spans = self.spans if keep is None else modify(self.spans, a, b, keep)
        checked = self.checked.copy()
        if spans != self.spans:
            for i, (x, y, *_) in enumerate(self.queue):
                if x < b and max(y, x + 1) > a:
                    checked.pop(str(i), None)
        if index is not None:
            checked[str(index)] = [
                a,
                b,
                {None: "Revisado", True: "Conservar", False: "Cortar"}[keep],
            ]
        self.commit(spans, checked)
        self.undo.append(old)
        self.redo.clear()

    def cut_many(self, cuts, index=None, machine=False):
        self.edit_many(cuts, False, index, machine)

    def edit_many(self, cuts, keep=False, index=None, machine=False):
        """Cut, or with `keep` restore, several intervals in one undo step. A person's
        edit completes review `index`; a machine edit is only recorded under it, for
        corrections to exclude. Recorded restores carry a third element, 1."""
        if not cuts:
            raise ValueError("No hay cortes que aplicar.")
        old = self.snapshot()
        spans = self.spans
        for a, b in cuts:
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= self.total:
                raise ValueError("Revisa el inicio y el fin.")
            spans = modify(spans, a, b, keep)
        checked = self.checked.copy()
        lo, hi = min(a for a, _ in cuts), max(b for _, b in cuts)
        for i, (x, y, *_) in enumerate(self.queue):
            if any(x < b and max(y, x + 1) > a for a, b in cuts):
                checked.pop(str(i), None)
        if index is not None and not machine:
            checked[str(index)] = [lo, hi, "Conservar" if keep else "Cortar"]
        record = [(a, b, 1) if keep else (a, b) for a, b in cuts]
        astra = {**self.astra, str(index): [*self.astra.get(str(index), []), *record]} if machine else None
        self.commit(spans, checked, astra=astra)
        self.undo.append(old)
        self.redo.clear()

    def machine_base(self):
        """The plan plus every cut a tool applied: what a person started from.

        Includes `automatico.json` in the montage folder (breath_cuts) and Astra's own
        cuts, so learning only sees human decisions."""
        spans = self.base
        root = Path(self.origin)
        auto = root / "automatico.json"
        stamp = None
        cuts = []
        if root.is_dir() and auto.is_file():
            stat = auto.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            cuts += [tuple(c) for c in read(auto)["cuts"]]
        cuts += [c for v in self.astra.values() for c in v]
        # Replaying every machine cut over every span on each edit was a second or
        # more on a heavy montage; the inputs rarely change between edits.
        key = (tuple(self.base), stamp, tuple(tuple(c) for c in cuts))
        if getattr(self, "_machine_base_key", None) == key:
            return self._machine_base
        for c in cuts:
            spans = modify(spans, int(c[0]), int(c[1]), len(c) > 2 and bool(c[2]))
        self._machine_base_key, self._machine_base = key, spans
        return spans

    def breath(self, a, b, enabled=True):
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= self.total:
            raise ValueError("Selecciona la toma de aire.")
        if enabled and not any(x <= a and b <= y for x, y in self.spans):
            raise ValueError("Selecciona audio conservado sin cruzar un corte.")
        updated = modify(self.breaths, a, b, enabled)
        if updated == self.breaths:
            return
        old = self.snapshot()
        self.commit(self.spans, self.checked, updated)
        self.undo.append(old)
        self.redo.clear()

    def reopen(self, index, mark=None):
        """Send an item back to review in one undo step: drop its confirmation and,
        with `mark`, keep it out of Astra's resolved list for this exact clip."""
        old = self.snapshot()
        checked = self.checked.copy()
        checked.pop(str(index), None)
        reopened = self.reopened | {mark} if mark else self.reopened
        if checked == self.checked and reopened == self.reopened:
            return
        self.commit(self.spans, checked, reopened=reopened)
        self.undo.append(old)
        self.redo.clear()

    def history(self, back):
        if self.collab is not None:
            # Undo reverts this person's own last change; redo reverts that revert.
            src, dst = (self.collab_undo, self.collab_redo) if back else (self.collab_redo, self.collab_undo)
            if src:
                target = src.pop()
                made = self.revert(target, "Deshacer" if back else "Rehacer")
                dst.append(made["id"])
            return
        src, dst = (self.undo, self.redo) if back else (self.redo, self.undo)
        if src:
            old = self.snapshot()
            self.commit(*src[-1])
            dst.append(old)
            src.pop()


def fragments(p):
    """Partition at original and live cut edges, even after a gap is restored."""
    edges = {}
    for spans, flag in ((p.base, 1), (p.spans, 2)):
        for a, b in spans:
            for edge in (a, b):
                edges[edge] = edges.get(edge, 0) ^ flag
    state = prev = 0
    for t in sorted({*edges, p.total}):
        if t > prev and state != 3:
            yield prev, t, bool(state & 2)
        state ^= edges.get(t, 0)
        prev = t
