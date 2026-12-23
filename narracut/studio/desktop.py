"""Local React editor with a restricted Qt WebChannel. Local-only instance coordination."""

import json
import sys
import urllib.error
import urllib.parse
import threading
import time
from collections import Counter
from copy import copy
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import (
    Property,
    QEvent,
    QObject,
    QSettings,
    Qt,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtNetwork import QAbstractSocket, QLocalServer, QLocalSocket
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from . import activity, astra, collab, finalize, ingest, library, memory, output, sync, triage, update
from .__main__ import LABELS, Job, play
from .acoustic import scan
from .assistant import Assistant
from .engine import Project, duration, export, fragments, read
from .engine import territories as divide_territories
from .overview import Indexer, envelope
from .peaks import reduce_peaks


def shared_root(project):
    """The montage folder if several people edit it (it holds colaboracion/)."""
    origin = Path(project.origin)
    return origin if origin.is_dir() and (origin / collab.FOLDER).is_dir() else None


def own_session(path):
    """This person's cached view of a shared montage, which remembers their raw path."""
    path = Path(path)
    folder = path / collab.FOLDER
    if not path.is_dir() or not folder.is_dir():
        return None
    own = folder / f"{collab.slug(collab.author_name())}.studio.json"
    return own if own.exists() else None


def join(project):
    root = shared_root(project)
    if root is not None and project.collab is None:
        project.attach(collab.Log(root / collab.FOLDER, collab.author_name(), project.key))
    return project


def display_parts(project):
    """Treat adjacent discard fragments as one cut even across a base edge."""
    parts = []
    for a, b, kept in fragments(project):
        if not kept and parts and not parts[-1][2] and parts[-1][1] == a:
            parts[-1] = (parts[-1][0], b, False)
        else:
            parts.append((a, b, kept))
    return parts


class LocalPage(QWebEnginePage):
    def acceptNavigationRequest(self, url, kind, main):
        return url == self.entry

    def javaScriptConsoleMessage(self, level, message, line, source):
        print("Studio", line, message[:500], file=sys.stderr)


class AnalysisJob(Job):
    phase = Signal(int, str)


class Bridge(QObject):
    updated = Signal(str, str)  # (version, package path): a newer Sona is downloaded
    # A background thread must never touch the web view: WebEngine aborts (CHECK) on
    # Windows. Threads emit this and Qt delivers it on the UI thread.
    posted = Signal(str, str)  # (event name, JSON value)

    @Property(str, constant=True)
    def initialScheme(self):
        return QApplication.styleHints().colorScheme().name.lower()

    @Property(str, constant=True)
    def initialTheme(self):
        value = self.preferences.value("appearance", "system")
        return value if value in ("light", "dark") else "system"

    @Slot(str)
    def saveTheme(self, value):
        if value in ("system", "light", "dark"):
            self.preferences.setValue("appearance", value)
            self.preferences.sync()
            if self.preferences.status() != QSettings.NoError:
                self.send("error", "No se pudo guardar la apariencia.")

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.preferences = QSettings("NarraCut", "Sona")
        if view is not None:
            QApplication.styleHints().colorSchemeChanged.connect(self.notify_scheme)
        self.assistant = Assistant(self)
        self.use_chatgpt = False
        self.awaiting = False
        self.loader = None
        self.p = None
        self.player = self.indexer = self.worker = None
        self.index = None
        self.exports = []
        self.cancel = threading.Event()
        self.closing = False  # the window asked to close: start nothing, close when idle
        self.auto = False
        self.paused = False  # pause is per session; only "auto" is saved
        self.revision = 0  # orders state snapshots sent by replies and events
        self.dirty = False
        self.presence = {"pos": None, "playing": False, "sel": [0, 0]}
        self.presence_dirty = False
        self.presence_at = 0.0
        self.resume = None  # last listening frame of this project, restored on open
        self.covered = None  # furthest frame ever reached: the split starts here
        self.resume_at = 0.0
        self.reviewed_cuts = []  # orange discarded ranges already listened to
        self.peers = []
        self.learn_lock = threading.Lock()
        self.learn_again = False
        self.learn_thread = None
        self.restored = None
        self.failure = ""
        self.job = ""
        self.reviews = []
        self.stages = {}
        self.external = {}
        self.since = time.time()
        self.poll = QTimer(self, interval=900)
        self.poll.timeout.connect(self.poll_tasks)
        self.update_ready = None  # (version, path) of a downloaded newer Sona
        self.update_applied = False
        self.updated.connect(self.offer_update)
        self.posted.connect(self.deliver)
        self.ui_thread = threading.get_ident()
        # Internet sync of the shared folder: one exchange at a time, off the UI thread.
        self.sync_thread = None
        self.sync_done = None
        self.sync_at = 0.0
        self.sync_status = {"at": None, "error": ""}
        self.heard = {}  # how far each shared list of verdicts was read

    @Slot(Qt.ColorScheme)
    def notify_scheme(self, scheme):
        self.send("appearance", scheme.name.lower())

    def remember_resume(self, pos, force=False):
        """Last listening frame of this project, saved (throttled) with its meta so
        reopening the project puts the cursor back where listening stopped. The
        furthest frame ever reached is kept separately: jumping back to listen
        again must not pull the split's starting point backwards."""
        if self.p is None or type(pos) is not int or not 0 <= pos <= self.p.total:
            return
        self.resume = pos
        self.covered = max(self.covered or 0, pos)
        now = time.time()
        if (force or now - self.resume_at >= 5) and getattr(self, "meta", None) is not None:
            self.resume_at = now
            try:
                self.persist()
            except OSError:
                pass

    def set_presence(self, pos="keep", playing=None, sel=None, force=False):
        """Where this person is listening, for the others' lines. Writes are throttled
        (a synced folder feels every one); state changes and pauses go out at once.
        pos=None clears the line (leaving the project); omit it to keep the place."""
        if pos != "keep":
            self.presence["pos"] = pos
            if pos is not None:
                self.remember_resume(pos)
        if playing is not None:
            self.presence["playing"] = playing
        if sel is not None:
            self.presence["sel"] = list(sel)
        self.presence_dirty = True
        now = time.time()
        if force or now - self.presence_at >= 1.5:
            self.flush_presence()

    def flush_presence(self):
        p = self.p
        if p is None or p.collab is None:
            return
        try:
            collab.write_presence(
                p.collab.folder,
                p.collab.author,
                p.key,
                self.presence["pos"],
                self.presence["playing"],
                self.presence["sel"],
            )
        except OSError:
            return  # presence is a courtesy line, never a reason to fail an edit
        self.presence_dirty = False
        self.presence_at = time.time()

    def poll_presence(self):
        p = self.p
        if p is None or p.collab is None:
            return
        now = time.time()
        if self.presence_dirty and now - self.presence_at >= 1.5:
            self.flush_presence()
        elif self.presence["pos"] is not None and now - self.presence_at >= 10:
            self.flush_presence()  # heartbeat, so a paused line does not expire
        try:
            peers = collab.read_presence(
                p.collab.folder,
                p.key,
                exclude=p.collab.author,
                exclude_device=collab.device_name(),
            )
        except OSError:
            return
        shown = [
            (x["author"], x.get("device", ""), x["pos"], x["playing"], tuple(x["sel"] or ()))
            for x in peers
        ]
        current = [
            (x["author"], x.get("device", ""), x["pos"], x["playing"], tuple(x["sel"] or ()))
            for x in self.peers
        ]
        if shown != current:
            self.peers = peers
            self.send("presence", peers)

    def learn_async(self):
        """Learning examples derive from the saved edit (the checkpoint is already
        durable), so they never hold up the reply that finishes a cut."""
        if not self.learn_lock.acquire(blocking=False):
            self.learn_again = True
            return

        def run():
            try:
                while True:
                    self.learn_again = False
                    if self.p is None:
                        break
                    try:
                        memory.sync(copy(self.p))
                    except (OSError, ValueError, RuntimeError, AttributeError) as exc:
                        self.post(
                            "error", f"Guardado. No se pudo actualizar el aprendizaje · {exc}"
                        )
                    if not self.learn_again or self.p is None:
                        break
            finally:
                self.learn_lock.release()

        self.learn_thread = threading.Thread(target=run, daemon=True)
        self.learn_thread.start()

    def learn_wait(self, seconds=0.25):
        # Learning usually finishes at once; on a heavy file it continues in the
        # background instead of holding the cut's reply, and the next edit re-syncs.
        if self.learn_thread is not None:
            self.learn_thread.join(seconds)

    def check_update(self):
        """Once per launch, in the background: fetch a newer Sona if the relay has one."""
        self.send("updateStatus", {"status": "checking", "version": update.current()})
        if not getattr(sys, "frozen", False):
            self.send("updateStatus", {"status": "dev", "version": update.current()})
            return

        def run():
            try:
                entry = update.check()
                if entry:
                    self.updated.emit(entry["version"], str(update.download(entry)))
                else:
                    self.post("updateStatus", {"status": "upToDate", "version": update.current()})
            except (OSError, ValueError, KeyError, urllib.error.URLError):
                self.post("updateStatus", {"status": "error", "version": update.current()})  # offline: next launch

        threading.Thread(target=run, daemon=True).start()

    def post(self, kind, value):
        """send() from any thread."""
        self.posted.emit(kind, json.dumps(value, allow_nan=False))

    def deliver(self, kind, payload):
        self.send(kind, json.loads(payload))

    def offer_update(self, version, path):
        self.update_ready = (version, Path(path))
        self.send("updateReady", version)
        self.send("updateStatus", {"status": "ready", "version": update.current(), "next": version})

    def sync_root(self):
        root = Path(self.p.origin) if self.p is not None else None
        return root if root is not None and root.is_dir() else None

    def poll_sync(self):
        """Exchange the shared files with the relay every few seconds; the merge that
        follows in poll_tasks takes in whatever arrived."""
        root = self.sync_root()
        if root is None or self.loader:
            return
        done, self.sync_done = self.sync_done, None
        if done is not None:
            was = self.sync_status["error"]
            if isinstance(done, dict):
                self.sync_status = {"at": time.time(), "error": ""}
                if done["conflicts"]:
                    self.sync_status["error"] = "Registros distintos en el servidor: " + ", ".join(
                        Path(n).stem for n in done["conflicts"])
                if done["changed"]:
                    self.send("notice", "El proyecto cambió en otro equipo · se vuelve a abrir")
                    self.open_project(str(root))
                    return
            else:
                self.sync_status["error"] = done
            if self.sync_status["error"] != was:
                self.send("state", self.state())
            if isinstance(done, dict):
                self.sync_status["moved"] = len(done["up"]) + len(done["down"])
            self.send("sync", self.sync_state())
        if self.sync_thread is not None and self.sync_thread.is_alive():
            return
        if time.time() - self.sync_at < sync.INTERVAL:
            return
        config = sync.read_config(root)
        if config is None:
            return
        self.sync_at = time.time()

        def run():
            try:
                self.sync_done = sync.step(root, config)
            except (OSError, ValueError) as exc:
                self.sync_done = str(exc)

        self.sync_thread = threading.Thread(target=run, daemon=True)
        self.sync_thread.start()

    def sync_state(self):
        root = self.sync_root()
        config = sync.read_config(root) if root is not None else None
        if config is None:
            return None
        return {"host": bool(config.get("host")), "code": sync.invitation(config),
                "server": urllib.parse.urlsplit(config["url"]).hostname, **self.sync_status}

    def sync_command(self, args):
        action, *rest = args
        root = self.sync_root()
        if root is None:
            raise ValueError("Abre el montaje desde su carpeta para sincronizarlo.")
        if action == "join":
            code, name = (rest + [None])[:2]
            if not isinstance(code, str):
                raise ValueError("Pega el código de sincronización.")
            if name:
                collab.save_name(name)
            sync.join(root, code)
            update.remember(*sync.parse_code(code))
            self.sync_status = {"at": time.time(), "error": ""}
            self.open_project(str(root))  # the shared logs and queue are here now
            return None
        if action == "leave":
            (root / sync.CONFIG).unlink(missing_ok=True)
            self.sync_status = {"at": None, "error": ""}
            return None
        raise ValueError("Acción de sincronización desconocida.")

    def poll_tasks(self):
        if self.p is None:
            return
        self.poll_sync()
        if self.p is None:
            return
        if self.p.collab is not None and not self.loader:
            self.merge_remote()
            self.poll_presence()
            self.adopt_heard()
        rows = activity.tasks(self.p.source, self.since, getattr(self.p, "sha", None))
        if rows != self.external:
            self.external = rows
            self.publish()

    def publish(self):
        self.send("pipeline", {**self.stages, **self.external})

    def stage(self, key, status="running", pct=None, **extra):
        row = dict(stage=key, status=status, pct=pct, **extra)
        if self.stages.get(key) != row:
            self.stages[key] = row
            self.publish()

    def indexed_progress(self, pct):
        if self.sender() == self.indexer:
            self.stage("wave", pct=pct)

    def phase(self, i, phase):
        if self.sender() != self.worker or i not in self.phases:
            return
        counts = self.phase_counts
        counts[self.phases[i]] -= 1
        self.phases[i] = phase
        counts[phase] += 1
        self.stage(
            "astra",
            pct=100 * counts["done"] // len(self.phases),
            counts=dict(counts),
            model=getattr(self.snapshot, "review_model", astra.MODEL),
            total=len(self.phases),
        )

    def send(self, kind, value):
        # Deliver updates independently of synchronous WebChannel command replies.
        if threading.get_ident() != self.ui_thread:
            self.post(kind, value)  # only the UI thread may touch the web view
            return
        if self.view:
            payload = json.dumps([kind, value], allow_nan=False)
            self.view.page().runJavaScript(
                "window.dispatchEvent(new CustomEvent('studio',{detail:"
                + payload
                + "}))"
            )

    def leave(self):
        if self.worker:
            raise ValueError("Espera a que termine el proceso actual.")
        self.stop()
        if self.presence["pos"] is not None:
            self.remember_resume(self.presence["pos"], force=True)
        self.set_presence(pos=None, playing=False, force=True)
        self.peers = []
        self.send("presence", [])
        self.poll.stop()
        if self.indexer:
            self.indexer.requestInterruption()
            self.indexer.wait()
            self.indexer = None

    def remember(self, path):
        try:
            # A montage folder names the project (the raw inside it is often just
            # "input.wav"); a loose file or .ncut names itself.
            name = (
                path.name
                if path.is_dir()
                else path.stem
                if path.suffix
                else self.p.source.stem
            )
            library.update(astra.HOME, path, name)
        except OSError as exc:
            self.send("error", f"No se pudo actualizar Recientes · {exc}")

    def open_media(self, path):
        file = Path(path)
        if file.is_dir() or file.suffix.lower() in {
            ".ncut",
            ".wav",
            ".mp3",
            ".aif",
            ".aiff",
            ".flac",
        }:
            return self.open_project(path)
        if file.suffix.lower() not in ingest.SUPPORTED:
            raise ValueError(
                "Selecciona un audio, un vídeo, un ZIP o un proyecto compatible."
            )
        if self.worker or self.loader or self.assistant.worker:
            raise ValueError("Espera a que termine la tarea actual.")
        if self.p:
            self.leave()
            self.p = self.index = None
            self.reviews, self.exports = [], []
            self.send("loaded", None)
        self.assistant.import_file(file)

    def open_project(self, path):
        if self.view is None:
            return self.load(path)
        if self.loader or self.worker:
            raise ValueError("Hay una tarea en curso.")
        self.stop()
        self.opening_path = Path(path)
        self.opening_status(1)
        self.prepared = None
        self.missing = False

        def prepare(job):
            try:
                file = Path(path).resolve()
                session = file if file.suffix.lower() == ".ncut" else None
                origin = Path(read(file)["origin"]) if session else file
                project = join(Project(origin, session=session or own_session(origin)))
                job.value.emit(2)
                self.prepared = (project, triage.results(project))
                job.value.emit(3)
            except FileNotFoundError:
                self.missing = True
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                IndexError,
                AttributeError,
            ) as exc:
                job.error.emit(str(exc))

        self.loader = Job(prepare)
        self.loader.value.connect(self.open_phase)
        self.loader.error.connect(self.report)
        self.loader.finished.connect(self.opened)
        self.loader.start()

    def opening_status(self, step):
        path = self.opening_path
        self.send(
            "opening",
            {
                "step": step,
                "path": str(path),
                "name": path.stem if path.suffix else path.name,
            },
        )

    def open_phase(self, step):
        if self.sender() == self.loader:
            self.opening_status(step)

    def opened(self):
        self.loader = None
        try:
            if self.prepared or self.missing:
                self.load(self.opening_path, self.prepared)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.send("error", str(exc))
        finally:
            self.prepared = None
            self.send("opening", False)

    def load(self, path, prepared=None):
        project = Path(path).resolve()
        if not project.exists():
            raise ValueError(
                "No se encuentra el proyecto. Ábrelo desde su nueva ubicación."
            )
        self.leave()
        savefile = None
        if project.suffix.lower() == ".ncut":
            savefile = project
            path = Path(read(project)["origin"])
        p = (
            prepared[0]
            if prepared
            else join(
                Project(
                    path,
                    lambda: QFileDialog.getOpenFileName(self.view, "Localizar el crudo")[0],
                    session=savefile or own_session(path),
                )
            )
        )
        if p.relinked:  # remember the located raw (its digest was already verified)
            try:
                p.commit(p.spans, p.checked)
            except (OSError, ValueError):
                pass
        path = Path(path).resolve()
        self.dirty = False
        self.paused = False
        self.index = None
        self.p = p
        self.presence = {"pos": None, "playing": False, "sel": [0, 0]}
        self.presence_dirty = False
        self.peers = []
        self.restored = None
        self.failure = ""
        self.meta = astra.HOME / "projects" / (p.key + ".json")
        data = read(self.meta) if self.meta.exists() else {}
        saved = data.get("resume")
        self.resume = saved if type(saved) is int and 0 <= saved <= p.total else None
        covered = data.get("covered")
        marks = [
            v
            for v in (saved, covered)
            if type(v) is int and 0 <= v <= p.total
        ]
        self.covered = max(marks, default=None)
        self.resume_at = 0.0
        reviewed = data.get("reviewed_cuts", [])
        self.reviewed_cuts = [list(v) for v in reviewed if isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v)]
        self.auto = data.get("auto", False)
        # Listening costs quota: a project never starts it by itself when it opens.
        # Reanudar análisis (or turning the review on) starts it for this session.
        self.paused = bool(self.auto)
        self.awaiting = False
        self.use_chatgpt = data.get("chatgpt", False)
        legacy = [i for i in data.get("overrides", []) if type(i) is int and 0 <= i < len(p.queue)]
        if legacy:  # index-keyed marks from older versions move into the project
            try:
                p.commit(p.spans, p.checked, reopened=p.reopened | {triage.signature(p, i) for i in legacy})
            except (OSError, ValueError):
                pass
        self.exports = [Path(x) for x in data.get("exports", []) if Path(x).is_file()]
        if not p.manual:
            root = path.parent if path.name == "draft" else path
            for x in (root / "escucha.mp3", root / "draft/voice.wav"):
                if x.is_file() and x not in self.exports:
                    self.exports.append(x)
        # Verdicts other machines already paid for come in before anything is heard.
        self.heard, adopted = {}, 0
        if p.collab is not None:
            try:
                triage.publish_all(p)
                adopted = triage.adopt_shared(p, self.heard)
            except OSError:
                pass
        self.reviews = prepared[1] if prepared and not adopted else triage.results(p)
        self.since = time.time()
        self.external = {}
        self.stages = {
            key: {"stage": key, "status": "done", "pct": 100}
            for key in ("source", "cache")
        }
        self.stages["wave"] = {"stage": "wave", "status": "running", "pct": None}
        if self.view:
            self.poll.start()
        self.indexer = Indexer(p)
        self.indexer.progress.connect(self.indexed_progress)
        self.indexer.finished.connect(self.indexed)
        self.indexer.start()
        self.remember(project)
        self.send("loaded", self.state())

    def indexed(self):
        if self.indexer and self.sender() == self.indexer:
            self.stage(
                "wave",
                "error" if self.indexer.error else "done",
                100,
                error=self.indexer.error,
            )
            self.index = self.indexer.result
            if self.indexer.error:
                self.send("error", self.indexer.error)
            self.indexer = None
            self.send("overview", self.peaks(0, self.p.total, 1500))

    def reopened(self, i):
        # Signatures scan the spans; skip the work in the usual case with no marks.
        return bool(self.p.reopened) and triage.signature(self.p, i) in self.p.reopened

    def persist(self):
        self.meta.parent.mkdir(parents=True, exist_ok=True)
        temp = self.meta.with_suffix(".tmp")
        data = {
            "exports": list(map(str, self.exports)),
            "auto": self.auto,
            "chatgpt": self.use_chatgpt,
        }
        if self.resume is not None:
            data["resume"] = self.resume
        if self.covered is not None:
            data["covered"] = self.covered
        if self.reviewed_cuts:
            data["reviewed_cuts"] = self.reviewed_cuts
        temp.write_text(json.dumps(data), encoding="utf-8")
        temp.replace(self.meta)

    def state(self):
        p = self.p
        if not p:
            return None
        self.revision += 1
        items = []
        for i, (a, b, reason, text) in enumerate(p.queue):
            result = self.reviews[i]
            status = (
                "done"
                if str(i) in p.checked
                else "human"
                if self.reopened(i)
                # Waiting for Astra only when it will listen; otherwise a person reviews it.
                else ("pending" if self.auto else "human")
                if not result
                else "auto"
                if result["auto"]
                else "human"
            )
            items.append(
                {
                    "id": i,
                    "a": a,
                    "b": b,
                    "reason": LABELS.get(reason, reason),
                    "text": text,
                    "status": status,
                    "review": result,
                    "suggested": triage.suggested(p, i, result),
                    "applied": p.astra.get(str(i)),
                }
            )
        files = []
        for i, path in enumerate(self.exports):
            try:
                info = sf.info(path)
                files.append(
                    {
                        "id": i,
                        "name": path.name,
                        "rate": info.samplerate,
                        "frames": info.frames,
                        "bytes": path.stat().st_size,
                        "path": str(path),
                    }
                )
            except (OSError, RuntimeError):
                continue
        parts = display_parts(p)
        if self.restored:
            a, b = self.restored
            if not any(x < b and y > a for x, y, k in parts):
                parts.append((a, b, True))
        return {
            "revision": self.revision,
            "paused": self.paused,
            "key": p.key,
            "projectPath": str(p.file)
            if p.file.suffix.lower() == ".ncut"
            else p.origin,
            "name": (
                p.file.stem
                if p.file.suffix.lower() == ".ncut"
                else Path(p.origin).name
                if Path(p.origin).is_dir()
                else p.source.stem
            ),
            "path": str(p.file),
            "saved": p.file.exists(),
            "rate": p.rate,
            "resume": self.resume,
            "frames": p.total,
            "duration": duration(p.spans, p.total),
            "items": items,
            "spans": p.spans,
            "breaths": p.breaths,
            "parts": parts,
            "reviewedCuts": self.reviewed_cuts,
            "exports": files,
            "auto": self.auto,
            "chatgpt": self.use_chatgpt,
            "job": self.job,
            "pipeline": {**self.stages, **self.external},
            "failure": self.failure,
            "undo": bool(p.collab_undo if p.collab else p.undo),
            "redo": bool(p.collab_redo if p.collab else p.redo),
            "collab": {
                "author": p.collab.author,
                "people": p.collab.people(),
                "folder": str(p.collab.folder),
                "territories": self.territories(),
            }
            if p.collab
            else None,
            "author": collab.author_name(),
            "sync": self.sync_state(),
            "manual": p.manual,
        }

    def territories(self):
        """Equal slices of the raw audio, never of the montage, so editing never moves
        a boundary. When the shared folder holds reparto.json, its start and people
        decide, identical on every machine: listening, confirming or a new device
        changes nothing. Without it, the whole raw is split among the humans in
        first-edit order (people are names, so one person on two devices is one)."""
        p = self.p
        split = collab.read_split(p.collab.folder)
        if split:
            names, start = split["people"], split["start"]
        else:
            names = [row["name"] for row in p.collab.roster()]
            if not any(collab.same(n, p.collab.author) for n in names) and p.collab.author.strip().lower() not in ("astra", "sona"):
                names.append(p.collab.author)
            start = 0
        zones = [
            {**t, "mine": collab.same(t["author"], p.collab.author)}
            for t in divide_territories(p.total, names, start=start)
        ]
        # Where this person left off: the end of their latest cut or restore.
        last = None
        for c in sorted(p.collab.changes.values(), key=lambda c: c["time"], reverse=True):
            if collab.same(c["author"], p.collab.author):
                edits = [op for op in c["ops"] if op and op[0] == "keep" and len(op) >= 3]
                if edits:
                    last = max(int(op[2]) for op in edits)
                    break
        for t in zones:
            if t["mine"] and last is not None:
                t["last"] = last
        return zones

    def peaks(self, l, r, w):
        # One formula at every zoom, level (RMS) plus a little peak: big up close,
        # never a solid block from afar, and no jump between the two readers.
        if r - l <= self.p.rate * 16:
            with sf.SoundFile(self.p.source) as f:
                f.seek(l)
                data = f.read(r - l, dtype="float32", always_2d=True)
            level = np.abs(data).max(axis=1)
            edges = (np.arange(w, dtype=np.int64) * len(level)) // w
            edges = np.minimum(edges, max(0, len(level) - 1))
            peak = np.maximum.reduceat(level, edges)
            counts = np.diff(edges, append=len(level)).clip(1)
            rms = np.sqrt(np.add.reduceat(level * level, edges) / counts)
        elif self.index is not None:
            x = envelope(self.index, l, r, w)
            peak, rms = x[:, 0], x[:, 1]
        else:
            return []
        return np.clip((rms * 1.45 + peak * 0.12) * 2.35, 0, 1).round(4).tolist()

    def stop(self, notify=True):
        if self.player:
            at = self.player.pos
            self.player.finished.disconnect(self.finished_play)
            self.player.value.disconnect(self.position)
            self.player.requestInterruption()
            self.player.wait()
            self.player.deleteLater()
            self.player = None
            self.set_presence(pos=at, playing=False, force=True)
        if notify:
            self.send("playing", False)

    def playback(self, args):
        self.stop(notify=False)  # restarting: the play button must not blink off
        p = self.p
        a, b, target, *options = args
        repeat_from = options[0] if options else None
        if repeat_from is not None and not 0 <= repeat_from <= a < b:
            raise ValueError("Bucle inválido.")
        source, rate, spans = p.source, p.rate, p.spans
        if target == "raw":
            spans = [(0, p.total)]
        elif isinstance(target, int):
            source = self.exports[target]
            info = sf.info(source)
            rate, spans = info.samplerate, [(0, info.frames)]
        if repeat_from is not None and duration(spans, b) <= duration(spans, a):
            a = repeat_from
        if a < 0 or duration(spans, b) <= duration(spans, a):
            self.send("playError", True)
            raise ValueError("No hay audio en esta selección.")
        breaths = p.breaths if target == "edit" else ()
        device = output.resolve()
        volume = output.volume()
        speed = getattr(self, "speed", 1.0)
        self.playing_args = [a, b, target, *options]
        self.set_presence(pos=a, playing=True, force=True)
        job = self.player = Job(
            lambda j: play(j, source, rate, spans, a, b, repeat_from, breaths, device, speed, volume)
        )
        job.pos = a
        job.value.connect(self.position)
        job.error.connect(self.report)
        job.finished.connect(self.finished_play)
        self.send("playing", True)
        job.start()

    def position(self, pos):
        if self.player and self.sender() == self.player:
            self.set_presence(pos=pos, playing=True)  # throttled inside; poll flushes
            self.send("position", pos)

    def finished_play(self):
        if self.player and self.sender() == self.player and self.player.isFinished():
            self.set_presence(pos=self.player.pos, playing=False, force=True)
            self.player.wait()
            self.player = None
            self.send("playing", False)
            self.send("end", True)

    def report(self, msg):
        self.send("error", msg)
        if self.sender() == self.worker:
            self.failure = msg

    def keep_for_training(self):
        """Every exported montage becomes training material: a snapshot of the final
        state (who cut what, what Astra did) in the project's entrenamiento/ folder,
        which the relay gathers from every machine. narracut.learning.corrections turns
        it into labels; only what a person changed or confirmed counts as one."""
        p, root = self.p, self.sync_root()
        if root is None or p.manual:
            return
        folder = root / sync.TRAINING
        stamp = time.strftime("%Y%m%d-%H%M%S")
        who = collab.slug(p.collab.author) if p.collab else "local"
        data = {
            "key": p.key,
            "source_sha256": getattr(p, "sha", None),
            "rate": p.rate,
            "frames": p.total,
            "base": p.base,
            "spans": p.spans,
            "checked": p.checked,
            "breaths": p.breaths,
            "astra": p.astra,
            "queue": [list(q[:3]) for q in p.queue],
            "people": p.collab.people() if p.collab else [],
            "exported": stamp,
            "by": who,
        }
        try:
            folder.mkdir(exist_ok=True)
            out = folder / f"{stamp}-{who}.json"
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(out)
        except OSError as exc:
            self.send("error", f"No se guardó el montaje para entrenar: {exc}")

    def join_with_code(self, args):
        """Join a shared montage from its invitation only: pick an empty folder, take the
        project from the relay, then locate this machine's copy of the raw."""
        code, name = (list(args) + [None])[:2]
        if not isinstance(code, str):
            raise ValueError("Pega el código de sincronización.")
        sync.parse_code(code)
        if self.worker or self.loader:
            raise ValueError("Espera a que termine la tarea en curso.")
        folder = QFileDialog.getExistingDirectory(self.view, "Carpeta para el montaje compartido")
        if not folder:
            return None
        root = Path(folder)
        if any(root.iterdir()) and not (root / "pendientes.csv").is_file():
            root = root / "montaje-compartido"
            root.mkdir(exist_ok=True)
        if name:
            collab.save_name(name)
        (root / collab.FOLDER).mkdir(parents=True, exist_ok=True)
        sync.join(root, code)
        update.remember(*sync.parse_code(code))
        if not (root / "draft" / "raw.json").is_file():
            raise ValueError("El servidor aún no tiene el proyecto completo; pide al anfitrión que abra Sona.")
        self.open_project(str(root))  # asks for the raw if its path is not on this machine
        return None

    LISTENERS = {"astra": None, "gemini": "gemini-4-hydrogen-xhigh"}

    def close_with_astra(self, listener):
        """Astra edits the whole recording and leaves in the queue only what it doubts:
        the same as `narracut.studio.finalize`, started from the app."""
        p, root = self.p, self.sync_root()
        if root is None or p.manual:
            raise ValueError("Abre el montaje desde su carpeta para que Astra lo cierre.")
        if not triage.words(p):
            raise ValueError("Falta palabras.json: prepara el montaje primero.")
        if listener not in self.LISTENERS:
            raise ValueError("Elige quién escucha.")
        if p.collab is None:
            # Astra edits as a collaborator; sharing first lets its cuts arrive live here.
            self.collaboration(["enable", collab.author_name()])
            self.send("state", self.state())

        def run(job):
            astra.LISTENER = self.LISTENERS[listener]
            try:
                def log(line):
                    self.finalize_detail = line
                    job.value.emit(-1)

                self.result = finalize.run(root, decide=True, read=True, log=log)
            finally:
                astra.LISTENER = None

        self.finalize_detail = ""
        self.background("finalize", run)

    def background(self, name, fn):
        if self.worker:
            raise ValueError("Ya hay una tarea en curso.")
        if self.closing:
            raise ValueError("Sona se está cerrando.")
        self.job = name
        self.failure = ""
        self.cancel.clear()
        self.result = None
        self.worker = AnalysisJob(fn)
        if name == "astra":
            self.phases = {
                i: "waiting"
                for i, row in enumerate(self.reviews)
                if not row and str(i) not in self.p.checked
            }
            self.phase_counts = Counter(self.phases.values())
            self.worker.phase.connect(self.phase)
            self.stage(
                name,
                pct=0,
                total=len(self.phases),
                counts={},
                model=getattr(self.snapshot, "review_model", astra.MODEL),
            )
        else:
            self.stage(name, pct=0)
            if name == "scan":
                self.stage("astra", "waiting")
        self.worker.finished.connect(self.complete)
        self.worker.error.connect(self.report)
        self.worker.value.connect(self.progress)
        self.worker.start()
        self.send("task", name)

    def progress(self, value):
        if not self.worker or self.sender() != self.worker:
            return
        if self.job == "astra":
            if (
                self.snapshot.spans != self.p.spans
                or self.snapshot.breaths != self.p.breaths
            ):
                return
            self.reviews[value] = self.results[value]
            if not self.reopened(value):
                self.send("review", [value, self.reviews[value]])
        elif self.job == "finalize":
            self.stage("finalize", pct=None, detail=self.finalize_detail)
        else:
            if self.stages[self.job]["pct"] != value:
                self.stage(self.job, pct=value)
                self.send("progress", value)

    def complete(self):
        p = self.p
        name = self.job
        self.worker = None
        self.job = ""
        try:
            if name == "scan" and self.result is not None:
                p.queue, p.scanned = self.result, True
                try:
                    p.commit(p.spans, p.checked)
                except (OSError, ValueError):
                    p.queue, p.scanned = [], False
                    raise
            if name == "scan" and self.result == []:
                self.send("notice", "No se detectaron repeticiones locales.")
            if name == "export" and self.result:
                self.stop()
                self.exports.insert(0, self.result)
                self.persist()
                self.keep_for_training()
            if name == "finalize" and self.result:
                report = self.result
                self.send(
                    "notice",
                    f"Astra editó toda la grabación · {len(report['open'])} dudas por escuchar, si quieres"
                    if report["status"] == "listo"
                    else "Astra no está respondiendo bien hoy: el montaje no cambió"
                    if report["status"] == "inestable" else "Astra dejó el cierre a medias"
                    + (" · sin cuota de audio, vuelve a intentarlo luego" if report["status"] == "pausado" else ""),
                )
                self.stage("finalize", "done", 100)
                self.open_project(str(self.sync_root()))  # the queue may have grown
                return
            if name == "scan":
                self.reviews = triage.results(p)
            elif name == "astra":
                for i, result in self.results.items():
                    if not self.dirty or triage.signature(
                        self.snapshot, i
                    ) == triage.signature(p, i):
                        self.reviews[i] = result
                if self.auto and not self.closing and self.apply_suggestions():
                    self.dirty = True
            if name == "astra" and self.errors and self.auto:
                self.failure = self.errors[-1]
            paused = self.cancel.is_set() and not self.failure
            status = "error" if self.failure else "paused" if paused else "done"
            if name == "scan" and (not p.queue or not self.auto):
                self.stages.pop("astra", None)
            self.stage(
                name,
                status,
                100 if status == "done" else self.stages[name]["pct"],
                error=self.failure,
            )
            self.send("state", self.state())
            if self.closing:
                if self.view:
                    QTimer.singleShot(0, self.view.close)
                return
            if (
                self.auto
                and p.queue
                and (name == "scan" or (self.dirty and not self.failure))
            ):
                self.dirty = False
                self.start_auto()
        except (OSError, ValueError, RuntimeError) as exc:
            self.failure = str(exc)
            if name == "scan":
                self.stages.pop("astra", None)
            self.stage(name, "error", error=self.failure)
            self.send("error", str(exc))
            self.send("state", self.state())

    def adopt_heard(self):
        """Take the verdicts that arrived from other machines since the last poll."""
        try:
            taken = triage.adopt_shared(self.p, self.heard)
        except OSError:
            return
        if taken:
            self.reviews = triage.results(self.p)
            self.send("state", self.state())

    def merge_remote(self):
        """Take other people's new changes and tell who did what."""
        try:
            found = self.p.merge()
        except (OSError, ValueError) as exc:
            self.send("error", f"Colaboración · {exc}")
            return
        if not found:
            return
        self.reviews = triage.results(self.p)
        if self.worker:
            self.dirty = True
        last = found[-1]
        more = f" y {len(found) - 1} cambios más" if len(found) > 1 else ""
        self.send("notice", f"{last['author']} · {last['label']}{more}")
        self.send("state", self.state())

    def collaboration(self, args):
        p = self.p
        action, *rest = args
        if action in ("enable", "rename"):
            root = Path(p.origin)
            if p.manual or not root.is_dir():
                raise ValueError("Guarda el montaje en una carpeta para colaborar.")
            name = collab.save_name(rest[0])
            if p.collab is not None and p.collab.author == name:
                return None
            folder = root / collab.FOLDER
            folder.mkdir(exist_ok=True)
            guide = folder / "LEEME.txt"
            if not guide.exists():
                guide.write_text(
                    "Cada persona escribe solo sus archivos <nombre>.jsonl (puntos de control:\n"
                    "cada corte se guarda y se confirma ahí antes de verse en pantalla; no los\n"
                    "edites ni los borres, son el historial común) y <nombre>.<equipo>.presence.json\n"
                    "(la línea de dónde está escuchando cada quien, por equipo). Comparte la carpeta del\n"
                    "montaje completa, con el mismo nombre de carpeta en cada equipo (iCloud\n"
                    "Drive, Dropbox, Syncthing o una unidad de red); cada persona necesita su\n"
                    "copia del crudo con la misma huella. <nombre>.studio.json es solo la vista\n"
                    "local de cada quien y se reconstruye desde los .jsonl.\n",
                    encoding="utf-8",
                )
            p.collab = None
            p.collab_undo, p.collab_redo = [], []
            p.attach(collab.Log(folder, name, p.key))
            self.presence = {"pos": None, "playing": False, "sel": [0, 0]}
            self.flush_presence()
            self.reviews = triage.results(p)
            return None
        if p.collab is None:
            raise ValueError("Activa la colaboración primero.")
        if action == "history":
            p.merge()
            conflicts = p.collab.conflicts()
            flagged = {i for pair in conflicts for i in pair}
            live = p.collab.active(p.collab.ordered())
            changes = [
                {
                    "id": c["id"],
                    "author": c["author"],
                    "time": c["time"],
                    "label": c["label"],
                    "undone": c["id"] not in live,
                    "revert": bool(c.get("revert")),
                    "conflict": c["id"] in flagged,
                    "mine": collab.same(c["author"], p.collab.author),
                }
                for c in reversed(p.collab.ordered()[-300:])
            ]
            return {"changes": changes, "conflicts": len(conflicts)}
        if action in ("revert", "restore"):
            (change,) = rest
            if not isinstance(change, str):
                raise ValueError("Cambio inválido.")
            self.stop()
            p.revert(change) if action == "revert" else p.restore(change)
            self.reviews = triage.results(p)
            return None
        raise ValueError("Acción de colaboración desconocida.")

    def apply_suggestions(self):
        """Apply the exact cuts Astra asked for with high certainty, once per review.

        The clip changes, so Astra listens again to the result: a clean montage lands in
        its resolved list, anything else goes to a person with the cut already made."""
        p = self.p
        applied = False
        for i, result in enumerate(self.reviews):
            cuts = triage.automatic(p, i, result)
            if not cuts or str(i) in p.checked or self.reopened(i):
                continue
            p.edit_many(cuts, result["accion"] == "restaurar", index=i, machine=True)
            applied = True
        if applied:
            self.learn_async()
            self.reviews = triage.results(p)
        return applied

    def start_auto(self):
        if self.worker or self.closing or self.paused:
            return
        p = copy(self.p)
        if not p.queue and p.manual and not p.scanned:

            def analyze(job):
                self.result = scan(p.source, job.value.emit, self.cancel.is_set)

            self.background("scan", analyze)
            return
        if not any(
            not row and str(i) not in p.checked for i, row in enumerate(self.reviews)
        ):
            return
        client = None
        if self.use_chatgpt:
            if self.assistant.selecting:
                self.awaiting = True
                return
            client = self.assistant.client  # read once: a recheck swaps it on a worker
            if (
                self.assistant.phase != "ready"
                or not self.assistant.audio
                or client is None
                or getattr(client, "dead", False)
                or client.process.poll() is not None
            ):
                self.awaiting = True
                self.failure = "Conecta ChatGPT con acceso a audio en Astra."
                self.stage("astra", "waiting", error=self.failure)
                self.send("state", self.state())
                return
            p.review_model = client.model
            p.review_effort = client.effort
        self.snapshot = p
        self.results = {}
        self.errors = []

        def run(job):
            def notify(i, result, error):
                if error:
                    self.errors.append(error)
                if result:
                    self.results[i] = result
                    job.value.emit(i)

            if client:
                triage.run(
                    p,
                    notify,
                    self.cancel,
                    workers=2,
                    indices=tuple(self.phases),
                    phase=job.phase.emit,
                    request=lambda prompt, audio: client.audio_review(
                        prompt, audio, self.cancel
                    ),
                )
            else:
                triage.run(
                    p,
                    notify,
                    self.cancel,
                    phase=job.phase.emit,
                    indices=tuple(self.phases),
                )

        self.background("astra", run)

    def change(self, args):
        self.stop()
        p = self.p
        op, *rest = args
        old_spans, old_breaths = p.spans, p.breaths
        if op in ("cut", "restore"):
            a, b = rest
            if type(a) is not int or type(b) is not int:
                raise ValueError("Los límites deben ser muestras enteras.")
            gap = (a, b, False) in display_parts(p)
            p.change(*rest, op == "restore")
            self.restored = (a, b) if gap and op == "restore" else None
        elif op in ("soften", "unsoften"):
            p.breath(*rest, enabled=op == "soften")
        elif op == "cutSuggested":
            (i,) = rest
            if type(i) is not int or not 0 <= i < len(p.queue) or str(i) in p.checked:
                raise ValueError("Elige una revisión abierta.")
            cuts = triage.suggested(p, i, self.reviews[i])
            if not cuts:
                raise ValueError("Astra no señaló un fragmento exacto en esta revisión.")
            p.edit_many(cuts, self.reviews[i]["accion"] == "restaurar", index=i)
        elif op in ("discardReview", "restoreReview"):
            (i,) = rest
            if type(i) is not int or not 0 <= i < len(p.queue):
                raise ValueError("Revisión inválida.")
            a, b = p.queue[i][:2]
            if a >= b or str(i) in p.checked:
                raise ValueError("Elige una revisión abierta con inicio y fin.")
            restore = op == "restoreReview"
            if restore and any(x < b and y > a for x, y in p.spans):
                raise ValueError("Selecciona un descarte completo.")
            p.change(a, b, keep=restore, index=i)
        elif op in ("undo", "redo"):
            p.history(op == "undo")
        elif op in ("confirm", "reopen"):
            i = rest[0]
            if type(i) is not int or not 0 <= i < len(p.queue):
                raise ValueError("Elige una revisión de la lista.")
            if op == "confirm" and str(i) in p.checked:
                return
            if op == "confirm":
                p.change(*p.queue[i][:2], index=i)
            else:
                p.reopen(i, triage.signature(p, i))
        self.learn_async()
        self.learn_wait()
        if op not in ("confirm", "reopen"):
            # Only re-read the affected listening windows, including fade margins.
            changed = [
                *memory.differences(old_spans, p.spans),
                *memory.differences(old_breaths, p.breaths),
            ]
            margin = max(2, round(0.003 * p.rate))
            for i in range(len(p.queue)):
                l, r = triage.bounds(p, i)
                if any(a < r + margin and b > l - margin for a, b, _ in changed):
                    fresh = triage.cached(p, i)
                    if fresh is None and self.reviews[i] and not self.auto:
                        # Without auto review nothing would listen again: keep the last
                        # verdict for reference, as a human decision, not in the queue.
                        fresh = {**self.reviews[i], "auto": False, "stale": True}
                    self.reviews[i] = triage.compare_previous(p, i, fresh)
            if self.worker:
                self.dirty = True
        if (
            self.auto
            and not self.worker
            and op
            in (
                "cut",
                "restore",
                "cutSuggested",
                "discardReview",
                "restoreReview",
                "soften",
                "unsoften",
                "undo",
                "redo",
            )
            and p.queue
        ):
            self.start_auto()

    @Slot(str, result=str)
    def call(self, message):
        try:
            name, args = json.loads(message)
            p = self.p
            if name == "copyChat" and isinstance(args, str):
                QApplication.clipboard().setText(args)
                return "true"
            if name == "assistant":
                self.assistant.action(args)
                return "true"
            if self.loader and name not in (
                "state",
                "library",
                "stop",
                "peaks",
                "drag",
                "presence",
                "profile",
                "fullscreen",
                "applyUpdate",
            ):
                raise ValueError("Abriendo proyecto…")
            if name == "drag":
                self.view.windowHandle().startSystemMove()
                return "null"
            if name == "applyUpdate":
                if self.update_ready:
                    update.apply(self.update_ready[1])
                    self.update_applied = True
                    QTimer.singleShot(0, self.view.close)
                return "null"
            if name == "fullscreen":
                self.view.toggle_full_screen()
                return "null"
            if name == "state":
                return json.dumps(self.state())
            if name == "library":
                return json.dumps(library.recent(astra.HOME))
            if name == "profile":
                author = p.collab.author if p is not None and p.collab is not None else collab.author_name()
                return json.dumps({"name": author})
            if name == "version":
                return json.dumps({"version": update.current(), "packaged": bool(getattr(sys, "frozen", False))})
            if name == "checkUpdate":
                self.check_update()
                return "null"
            if name == "home":
                self.leave()
                self.p = self.index = None
                self.reviews, self.exports = [], []
                self.send("loaded", None)
                return "null"
            if name in ("recent", "forget"):
                if not any(row["path"] == args for row in library.recent(astra.HOME)):
                    raise ValueError("Proyecto fuera de Recientes.")
                if name == "forget":
                    return json.dumps(library.update(astra.HOME, args))
                self.open_project(args)
                return "null"
            if name in ("openPrepared", "showPrepared"):
                path = self.assistant.tools.projects.get(args)
                if not path:
                    raise ValueError("Abre el proyecto desde Recientes.")
                if name == "openPrepared":
                    self.open_project(str(path))
                else:
                    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
                return "null"
            if name == "open":
                if self.worker:
                    raise ValueError(
                        "Espera o pausa el proceso actual antes de abrir otro proyecto."
                    )
                if args == "folder":
                    path = QFileDialog.getExistingDirectory(self.view, "Abrir montaje")
                else:
                    path = QFileDialog.getOpenFileName(
                        self.view,
                        "Abrir archivo",
                        "",
                        "Proyectos (*.ncut)"
                        if args == "project"
                        else "Medios ("
                        + " ".join("*" + ext for ext in sorted(ingest.SUPPORTED))
                        + ")",
                    )[0]
                if path:
                    self.open_media(path)
            elif name == "peaks":
                l, r, w = args
                if 0 <= l < r <= p.total and 1 <= w <= 5000:
                    return json.dumps(self.peaks(l, r, w))
            elif name == "play":
                self.playback(args)
            elif name == "presence":
                if p is not None and p.collab is not None and isinstance(args, dict):
                    pos = args.get("pos")
                    sel = args.get("sel")
                    if pos is not None and not (type(pos) is int and 0 <= pos <= p.total):
                        raise ValueError("Posición de escucha inválida.")
                    if not (
                        isinstance(sel, list)
                        and len(sel) == 2
                        and all(type(v) is int and 0 <= v <= p.total for v in sel)
                    ):
                        sel = None
                    was = self.presence["playing"]
                    self.set_presence(
                        pos=pos,
                        playing=bool(args.get("playing")),
                        sel=sel,
                        force=bool(args.get("playing")) != was or pos is None,
                    )
            elif name == "pause":
                current = self.player
                self.stop()
                return json.dumps(current.pos if current else None)
            elif name == "change":
                self.change(args)
            elif name == "markReviewed":
                if not (isinstance(args, list) and len(args) == 2 and all(type(x) is int for x in args) and 0 <= args[0] < args[1] <= p.total):
                    raise ValueError("Selecciona un corte válido.")
                if args not in self.reviewed_cuts:
                    self.reviewed_cuts.append(args)
                    self.persist()
                    self.send("state", self.state())
            elif name == "output":
                if args is None:
                    # Rescanning restarts PortAudio, so only while nothing plays.
                    return json.dumps(
                        {"devices": output.devices(refresh=not self.player), "chosen": output.chosen(), "volume": output.volume()}
                    )
                if "name" in args:
                    output.choose(args.get("name"))
                if "volume" in args:
                    output.set_volume(args["volume"])
                if self.player:
                    # Continue from the same point on the new device.
                    a, b, target, *options = self.playing_args
                    self.playback([max(a, self.player.pos), b, target, *options])
                return json.dumps({"devices": output.devices(refresh=False), "chosen": output.chosen(), "volume": output.volume()})
            elif name == "speed":
                from .speed import SPEEDS

                if args not in SPEEDS:
                    raise ValueError("Velocidad no disponible.")
                self.speed = float(args)
                if self.player:
                    a, b, target, *options = self.playing_args
                    self.playback([max(a, self.player.pos), b, target, *options])
                return json.dumps(self.speed)
            elif name == "collab":
                found = self.collaboration(args)
                if found is not None:
                    return json.dumps(found)
            elif name == "joinCode":
                self.join_with_code(args)
                return "null"
            elif name == "sync":
                if self.sync_command(args) is None and args[0] == "join":
                    return "null"  # the project reopens with the shared files
            elif name == "finalize":
                self.close_with_astra(args)
            elif name == "hold":
                # Pause stops new uploads for this session; resume listens to what is left.
                self.paused = bool(args)
                if self.paused and self.job in ("astra", "scan"):
                    self.cancel.set()
                elif not self.paused:
                    self.failure = ""
                    if self.auto:
                        self.start_auto()
            elif name == "auto":
                if isinstance(args, dict):
                    if self.worker:
                        raise ValueError(
                            "Pausa la revisión antes de cambiar la conexión."
                        )
                    self.use_chatgpt = bool(args.get("chatgpt"))
                    args = args.get("enabled")
                self.auto = bool(args)
                self.paused = False
                self.persist()
                if args:
                    self.start_auto()
                elif self.job in ("astra", "scan"):
                    self.cancel.set()
            elif name in ("save", "saveas"):
                # Ctrl+S saves in place, writing the current state even when the
                # last edit already autocommitted. Only a project that has no
                # .ncut yet (or an explicit save-as) asks where to put it.
                if name == "save" and p.file.suffix.lower() == ".ncut":
                    p.commit(p.spans, p.checked, p.breaths, p.reopened, p.astra)
                    self.remember(p.file.resolve())
                else:
                    path = QFileDialog.getSaveFileName(
                        self.view,
                        "Guardar proyecto",
                        p.source.stem + ".ncut",
                        "Sona (*.ncut)",
                    )[0]
                    if not path:
                        return "null"
                    new = Path(path)
                    if new.suffix.lower() != ".ncut":
                        new = Path(path + ".ncut")
                    if new.exists() and new != p.file:
                        raise ValueError("Elige un nombre de proyecto nuevo.")
                    old = p.file, p.version
                    if new != p.file:
                        p.file, p.version = new, None
                    try:
                        p.commit(p.spans, p.checked, p.breaths, p.reopened, p.astra)
                    except OSError:
                        p.file, p.version = old
                        raise
                    self.remember(new.resolve())
            elif name == "export":
                fmt, l, r = args
                if fmt not in ("wav", "flac", "mp3") or not 0 <= l < r <= p.total:
                    raise ValueError("Intervalo o formato inválido.")
                path = QFileDialog.getSaveFileName(
                    self.view,
                    "Exportar audio",
                    p.source.stem + " - edición." + fmt,
                    fmt.upper() + " (*." + fmt + ")",
                )[0]
                if path:
                    dest = Path(path)
                    if dest.suffix.lower() != "." + fmt:
                        dest = Path(path + "." + fmt)
                    if dest.exists():
                        raise ValueError(
                            "Elige un nombre nuevo para no sobrescribir archivos."
                        )
                    spans, breaths = p.spans, p.breaths

                    def render(job):
                        export(p.source, spans, l, r, dest, job.value.emit, breaths)
                        self.result = dest

                    self.background("export", render)
            elif name == "reveal":
                QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str(self.exports[args].parent))
                )
            elif name == "stop":
                self.stop()
            return (
                json.dumps(self.state())
                if name in ("change", "save", "saveas", "auto", "hold", "collab", "sync")
                else "null"
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
        ) as exc:
            return json.dumps({"error": str(exc)})


class Window(QWebEngineView):
    def showEvent(self, event):
        super().showEvent(event)
        if sys.platform == "darwin" and QApplication.platformName() == "cocoa":
            # AppKit owns the traffic lights and their layout, including full screen.
            from ctypes import CDLL, CFUNCTYPE, c_bool, c_char_p, c_long, c_void_p

            objc = CDLL("/usr/lib/libobjc.A.dylib")
            selector = objc.sel_registerName
            selector.restype = c_void_p
            selector.argtypes = [c_char_p]
            objc.objc_getClass.restype = c_void_p
            objc.objc_getClass.argtypes = [c_char_p]
            send = ("objc_msgSend", objc)
            get = CFUNCTYPE(c_void_p, c_void_p, c_void_p)(send)
            set_integer = CFUNCTYPE(None, c_void_p, c_void_p, c_long)(send)
            window = get(int(self.winId()), selector(b"window"))
            set_integer(window, selector(b"setTitleVisibility:"), 1)
            if window and not get(window, selector(b"toolbar")):
                toolbar = get(objc.objc_getClass(b"NSToolbar"), selector(b"new"))
                CFUNCTYPE(None, c_void_p, c_void_p, c_bool)(send)(
                    toolbar, selector(b"setShowsBaselineSeparator:"), False
                )
                # NSWindowToolbarStyleUnified, with the web controls below the overlay.
                set_integer(window, selector(b"setToolbarStyle:"), 3)
                CFUNCTYPE(None, c_void_p, c_void_p, c_void_p)(send)(
                    window, selector(b"setToolbar:"), toolbar
                )
                CFUNCTYPE(None, c_void_p, c_void_p)(send)(toolbar, selector(b"release"))

    def toggle_full_screen(self):
        if self.isFullScreen():
            self.showNormal()
            if sys.platform != "darwin":
                self.showMaximized()  # back to the window Sona opens with
        else:
            self.showFullScreen()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and (
            event.key() == Qt.Key_F11
            # ⌃⌘F on a Mac: Qt calls ⌘ Control and ⌃ Meta there.
            or (
                sys.platform == "darwin"
                and event.key() == Qt.Key_F
                and event.modifiers() & Qt.ControlModifier
                and event.modifiers() & Qt.MetaModifier
            )
        ):
            self.toggle_full_screen()
            return True
        if (
            event.type() == QEvent.NativeGesture
            and event.gestureType() == Qt.ZoomNativeGesture
        ):
            return True
        if event.type() == QEvent.Wheel and event.modifiers() & Qt.ControlModifier:
            return True
        return super().eventFilter(obj, event)

    def dragEnterEvent(self, e):
        if (
            self.bridge.assistant.phase == "ready"
            and e.mimeData().hasUrls()
            and len(e.mimeData().urls()) == 1
            and e.mimeData().urls()[0].isLocalFile()
        ):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        self.dragEnterEvent(e)

    def dropEvent(self, e):
        self.dragEnterEvent(e)
        if not e.isAccepted():
            return
        path = Path(e.mimeData().urls()[0].toLocalFile())
        try:
            self.bridge.open_media(path)
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            self.bridge.send("error", str(exc))

    def closeEvent(self, e):
        b = self.bridge
        if b.worker:
            if b.job != "export":
                b.closing = True  # complete() closes the window once the batch stops
                b.cancel.set()
            e.ignore()
            b.send(
                "error",
                "Espera a que termine la exportación."
                if b.job == "export"
                else "Terminando las escuchas en curso. Sona se cerrará al finalizar.",
            )
            return
        if b.loader:  # only once the close is accepted, or the loader never clears
            b.loader.finished.disconnect(b.opened)
            b.loader.wait()
        if b.update_ready and not b.update_applied:
            try:
                update.apply(b.update_ready[1])  # installs once Sona has exited
                b.update_applied = True
            except (OSError, ValueError):
                pass
        b.assistant.shutdown()
        b.stop()
        if b.indexer:
            b.indexer.requestInterruption()
            b.indexer.wait()
        super().closeEvent(e)


def window(path=None):
    view = Window()
    if sys.platform == "darwin":
        view.setWindowFlags(
            view.windowFlags() | Qt.ExpandedClientAreaHint | Qt.NoTitleBarBackgroundHint
        )
        view.setAttribute(Qt.WA_ContentsMarginsRespectsSafeArea, False)
    view.setContextMenuPolicy(Qt.NoContextMenu)
    page = LocalPage(view)
    page.entry = QUrl.fromLocalFile(str(Path(__file__).parent / "ui" / "index.html"))
    view.setPage(page)
    view.setAcceptDrops(True)
    page.zoomFactorChanged.connect(
        lambda factor: page.setZoomFactor(1.0) if factor != 1 else None
    )
    view.installEventFilter(view)
    if view.focusProxy():
        view.focusProxy().installEventFilter(view)
    page.settings().setAttribute(
        QWebEngineSettings.LocalContentCanAccessRemoteUrls, False
    )
    view.setWindowTitle("Sona")
    view.resize(1360, 810)
    view.setMinimumSize(880, 590)
    view.bridge = Bridge(view)
    channel = QWebChannel(page)
    view.channel = channel
    channel.registerObject("studio", view.bridge)
    page.setWebChannel(channel)
    if path:
        try:
            view.bridge.load(path)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            QMessageBox.warning(view, "Proyecto", str(exc))
    view.load(page.entry)
    return view


def replace_previous(view):
    # Local user only. Never interrupt an active export or analysis.
    import hashlib

    name = "sona-" + hashlib.sha256(str(Path.home()).encode()).hexdigest()[:16]
    client = QLocalSocket()
    client.connectToServer(name)
    if client.waitForConnected(300):
        client.write(b"replace")
        client.waitForBytesWritten(500)
        if not client.waitForReadyRead(3000) or bytes(client.readAll()) != b"ok":
            return False
    server = view.server = QLocalServer(view)
    server.setSocketOptions(QLocalServer.UserAccessOption)
    if not server.listen(name):
        if server.serverError() != QAbstractSocket.AddressInUseError:
            return False
        QLocalServer.removeServer(name)
        if not server.listen(name):
            return False

    def incoming():
        peer = server.nextPendingConnection()

        def respond():
            if peer.bytesAvailable() < 7:
                return
            if bytes(peer.read(7)) != b"replace":
                return
            busy = (
                view.bridge.worker or view.bridge.loader or view.bridge.assistant.worker
            )
            if not busy:
                server.close()
            peer.write(b"busy" if busy else b"ok")
            peer.flush()
            peer.disconnectFromServer()
            if busy:
                view.raise_()
                view.activateWindow()
                view.bridge.send(
                    "notice", "Espera a que termine la tarea para reiniciar Sona."
                )
            else:
                view.close()

        peer.readyRead.connect(respond)
        peer.disconnected.connect(peer.deleteLater)
        if peer.bytesAvailable():
            respond()

    server.newConnection.connect(incoming)
    return True


def app_icon():
    """The window icon, or None on a Mac app bundle: there the Dock already shows the
    bundle's .icns, sized with the system margin, and a runtime icon would replace it."""
    if sys.platform == "darwin":
        if getattr(sys, "frozen", False):
            return None
        bundled = Path(__file__).resolve().parents[2] / "Sona.app/Contents/Resources/Sona.icns"
        return bundled if bundled.exists() else None
    return Path(__file__).parent / "ui" / "sona.ico"


def main():
    if "--check" in sys.argv:
        # Smoke test for packaged builds: imports, UI files and native peaks load.
        from . import peaks

        ui = Path(__file__).parent / "ui" / "index.html"
        print("ui", ui.exists(), "native", peaks._native is not None)
        sys.exit(0 if ui.exists() else 1)
    app = QApplication(sys.argv)
    app.setApplicationDisplayName("Sona")
    icon = app_icon()
    if icon is not None:
        app.setWindowIcon(QIcon(str(icon)))
    view = window()
    if not replace_previous(view):
        sys.exit(0)
    if len(sys.argv) > 1:
        view.loadFinished.connect(
            lambda ok: view.bridge.open_project(sys.argv[1]) if ok else None
        )
    view.showMaximized()
    view.bridge.check_update()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
