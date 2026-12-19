"""Run setup and text turns off the GUI thread."""

import json
import tarfile
import threading
import uuid
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import QObject, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices

from . import astra, codex, ingest
from .__main__ import Job


class Assistant(QObject):
    update = Signal(str, object)
    browser = Signal(str)

    def __init__(self, bridge):
        super().__init__(bridge)
        self.bridge = bridge
        self.worker = None
        self.client = None
        self.session = None
        self.tools = ingest.MediaTools()
        self.models = {}
        self.selecting = False
        self.settings = astra.HOME / "model.json"
        self.audio = False
        self.phase = "idle"
        self.version = ""
        self.repaired = set()  # what this launch already fixed by itself: install, login
        self.closed = False
        self.stop = threading.Event()
        self.update.connect(self.publish)
        self.browser.connect(self.authorize)

    @Slot(str)
    def authorize(self, url):
        if not QDesktopServices.openUrl(QUrl(url)):
            self.stop.set()
            self.bridge.send("error", "No se pudo abrir el navegador.")

    def oauth(self, url):
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in (
            "auth.openai.com",
            "chatgpt.com",
            "auth0.openai.com",
        ):
            raise ValueError("Dirección de inicio de sesión no válida.")
        self.browser.emit(url)

    @Slot(str, object)
    def publish(self, kind, data):
        if self.closed:
            return
        if kind == "phase":
            self.phase = data["phase"]
        if kind == "projects":
            from . import library

            try:
                library.update_many(
                    astra.HOME, ((item["path"], item["name"]) for item in data)
                )
                self.bridge.send("libraryChanged", None)
            except OSError:
                self.bridge.send("error", "No se pudo actualizar Recientes.")
        self.bridge.send("assistant", [kind, data])

    def status(self, phase, detail=""):
        self.update.emit(
            "phase",
            {
                "phase": phase,
                "version": self.version,
                "model": self.client.model if self.client else astra.MODEL,
                "effort": self.client.effort if self.client else None,
                "models": list(self.models.values()),
                "audio": self.audio,
                "detail": detail,
            },
        )

    def setup(self, action):
        if action == "install":
            self.status("install")
            codex.install(
                lambda percent: self.update.emit("progress", percent), self.stop
            )
            if self.stop.is_set():
                self.status("missing")
                return
        def found(stage, version):
            self.version = version
            self.status(stage)

        if (
            action == "check"
            and self.phase == "ready"
            and self.client
            and self.client.process.poll() is None
        ):
            self.status("account")
            self.client.account = self.client.read_account()
        elif action != "login":
            if self.client:
                self.client.close()
            self.session = None
            self.tools = ingest.MediaTools()
            self.audio = False
            self.client = None
            self.version = ""
            self.status("checking")
            self.client = codex.discover(found)
            if not self.client and "install" not in self.repaired:
                # Opening Sona sets itself up: no Codex anywhere, so install it now.
                self.repaired.add("install")
                self.status("install")
                codex.install(lambda percent: self.update.emit("progress", percent), self.stop)
                if not self.stop.is_set():
                    self.client = codex.discover(found)
        if not self.client:
            self.status("missing")
            return
        if (
            "codex" not in self.repaired
            and codex.older(self.version, codex.VERSION)
            and not (codex.PRIVATE / codex.EXE).exists()
        ):
            # Keep Codex current by itself: install the version Sona is pinned to, just for
            # Sona. The ChatGPT session lives in the Codex folder, so it carries over.
            self.repaired.add("codex")
            try:
                self.status("install")
                codex.install(lambda percent: self.update.emit("progress", percent), self.stop)
                fresh = None if self.stop.is_set() else codex.discover(found)
                if fresh is not None:
                    self.client.close()
                    self.client = fresh
            except (OSError, ValueError):
                pass  # the Codex already found keeps working
        if self.client.account != "chatgpt":
            # ChatGPT is optional: without a session Sona works and offers to connect.
            if action != "login":
                self.status("login")
                return
            self.status("browser")
            self.client.authenticate(self.oauth, self.stop)
        self.status("model")
        self.models = self.client.catalog()
        try:
            saved = json.loads(self.settings.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                saved = {}
        except (OSError, ValueError):
            saved = {}
        model = saved.get("model")
        if not isinstance(model, str) or model not in self.models:
            available = [
                name for name, row in self.models.items() if "audio" in row["modes"]
            ]
            model = (
                astra.MODEL
                if astra.MODEL in available or not available
                else available[0]
            )
        spec = self.models[model]
        effort = saved.get("effort")
        self.select(model, effort if effort in spec["levels"] else spec["default"])

    def select(self, model, effort):
        spec = self.models.get(model)
        if not spec or effort not in (spec["levels"] or [None]):
            raise ValueError("Modelo o razonamiento no disponible en esta cuenta.")
        if not self.session or self.client.model != model:
            new_session = self.client.thread(model=model)
            if self.session:
                self.client.rpc("thread/unsubscribe", {"threadId": self.session})
                self.tools = ingest.MediaTools()
                self.update.emit("clear", True)
            self.session = new_session
        self.client.model = model
        self.client.effort = effort
        self.audio = "audio" in spec["modes"]
        self.status("ready")

    def import_file(self, path):
        token = uuid.uuid4().hex
        self.tools.files[token] = Path(path)
        self.action(["prepare", token])

    def action(self, args):
        action = args[0]
        if action == "stop":
            self.stop.set()
            return
        if self.worker:
            raise ValueError("Espera a que termine el proceso.")
        if action not in (
            "check",
            "login",
            "install",
            "prepare",
            "message",
            "reset",
            "select",
        ):
            raise ValueError("Acción no disponible")
        if (
            action in ("check", "login", "install", "select")
            and self.bridge.job in ("scan", "astra")
            and self.phase == "ready"
            and self.bridge.use_chatgpt
        ):
            raise ValueError("Pausa la revisión para comprobar la conexión.")
        if action == "install" and self.phase != "missing":
            raise ValueError("Comprueba primero si Codex está instalado.")
        if (
            action in ("prepare", "message", "reset", "select")
            and self.phase != "ready"
        ):
            raise ValueError("Conecta ChatGPT primero.")
        if action == "message" and not (
            isinstance(args[1], str) and 0 < len(args[1].strip()) <= 16000
        ):
            raise ValueError("Escribe hasta 16.000 caracteres.")
        if action == "prepare":
            if args[1] not in self.tools.files:
                raise ValueError("Vuelve a buscar el archivo.")
            self.update.emit("preparing", self.tools.files[args[1]].name)
        self.selecting = action == "select"
        self.stop.clear()

        def work(job):
            chat = action in ("message", "reset", "prepare")
            error = ""
            try:
                if action == "prepare":
                    self.tools.run(
                        "preparar_proyecto",
                        {"fuente": args[1], "nombre": "", "ajuste": "original"},
                        self.update.emit,
                        self.stop,
                    )
                elif action == "select":
                    self.select(*args[1:])
                    self.settings.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self.settings.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps(
                            {"model": self.client.model, "effort": self.client.effort}
                        ), encoding="utf-8"
                    )
                    tmp.replace(self.settings)
                elif not chat:
                    self.setup(action)
                else:
                    if action == "reset":
                        if self.session:
                            self.client.rpc(
                                "thread/unsubscribe", {"threadId": self.session}
                            )
                        self.session = None
                        self.tools = ingest.MediaTools()
                        self.update.emit("clear", True)
                    else:
                        if not self.session:
                            self.session = self.client.thread()
                        self.tools.message(args[1])
                        self.client.turn(
                            self.session,
                            [{"type": "text", "text": args[1]}],
                            self.update.emit,
                            self.stop,
                            tools=self.tools,
                        )
            except (
                ValueError,
                OSError,
                RuntimeError,
                LookupError,
                TypeError,
                tarfile.TarError,
            ) as exc:
                error = (
                    str(exc)
                    if type(exc) in (ValueError, RuntimeError)
                    else "No se pudo conectar. Comprueba tu red y vuelve a intentarlo."
                )
                if action == "prepare":
                    if type(exc) is not ValueError:
                        error = "No se pudo importar. Comprueba el formato, los permisos y el espacio libre."
                    if self.stop.is_set():
                        error = ""
                elif action == "select":
                    self.update.emit("selectionError", error)
                elif not chat:
                    self.status(
                        "login"
                        if action == "login"
                        and self.client
                        and self.client.account != "chatgpt"
                        else "error",
                        error,
                    )
                elif self.client.process.poll() is not None:
                    self.status("error", error)
            finally:
                if chat:
                    self.update.emit(
                        "end", {"error": error, "stopped": self.stop.is_set()}
                    )

        self.worker = Job(work)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def finished(self):
        self.worker.wait()
        self.selecting = False
        self.worker = None
        if self.closed:
            return
        if (
            self.phase == "ready"
            and self.bridge.p
            and self.bridge.auto
            and self.bridge.use_chatgpt
            and self.bridge.awaiting
        ):
            self.bridge.awaiting = False
            self.bridge.start_auto()

    def shutdown(self):
        self.closed = True
        self.stop.set()
        if self.client:
            self.client.close()
        if self.worker:
            self.worker.wait()
        if self.client:
            self.client.close()
