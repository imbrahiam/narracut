import collections
import sys
import queue
import threading
from pathlib import Path

import sounddevice as sd
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import astra, memory
from .acoustic import scan
from .controls import (
    MODES,
    MONO,
    C,
    ReviewRow,
    apply_theme,
    glyph,
    icon,
    setting,
    style,
    tool,
)
from .engine import Project, blocks, duration, export, fragments
from .overview import Indexer, Navigator
from .wave import Wave, stamp

LABELS = {
    "editorial": "Prioridad",
    "active_gap": "Audio sin texto",
    "review": "Posible reinicio",
    "voiced_suffix": "Final de voz",
    "voiced_edge": "Borde de voz",
    "unaligned": "Sin alinear",
    "alignment_gap": "Hueco",
    "competing": "Otra toma",
    "prior_cut": "Corte previo",
    "duda": "Duda del plan",
    "auditoría": "Auditoría",
    "respiración": "Respiración",
    "sonido": "Sonido sin texto",
}


class Job(QThread):
    value = Signal(int)
    error = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.fn(self)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            sd.PortAudioError,
        ) as exc:
            self.error.emit(str(exc))


def play(job, source, rate, spans, a, b, repeat_from=None, breaths=(), device=None, speed=1.0, volume=1.0):
    """Play on `device`, an (index, output channels) pair; None is the system default.
    `speed` above 1 plays faster at the same pitch."""
    from . import output

    index, available = device or (None, 2)
    channels = output.stream_channels(available)
    stream = sd.OutputStream(
        samplerate=rate,
        channels=channels,
        dtype="float32",
        latency="low",
        device=index,
    )
    stream.start()
    try:
        _play_stream(job, stream, channels, source, rate, spans, a, b, repeat_from, breaths, speed, volume)
    finally:
        # Stopping a device takes ~0.1 s (CoreAudio). Do it off this thread so a pause
        # returns, and the next play starts, at once.
        # A pause discards what the device holds; the natural end lets it finish.
        drain = not job.isInterruptionRequested()
        threading.Thread(target=_close, args=(stream, drain), daemon=True).start()


def _close(stream, drain):
    try:
        stream.stop() if drain else stream.abort()
        stream.close()
    except sd.PortAudioError:
        pass


def _play_stream(job, stream, channels, source, rate, spans, a, b, repeat_from, breaths, speed, volume):
    from . import output
    from .speed import Stretch

    if True:
        stretch = Stretch(speed, rate, channels) if speed != 1 else None
        # Disk reads run ahead of PortAudio. A slow filesystem or antivirus scan
        # therefore cannot interrupt the real-time output thread.
        while not job.isInterruptionRequested():
            chunks = queue.Queue(maxsize=8)
            sentinel = object()
            failure = []

            def read_ahead():
                try:
                    for item in blocks(source, spans, a, b, 2048, breaths):
                        while not job.isInterruptionRequested():
                            try:
                                chunks.put(item, timeout=0.1)
                                break
                            except queue.Full:
                                pass
                        if job.isInterruptionRequested():
                            break
                except BaseException as exc:
                    failure.append(exc)
                finally:
                    while True:
                        try:
                            chunks.put(sentinel, timeout=0.1)
                            break
                        except queue.Full:
                            if job.isInterruptionRequested():
                                return

            reader = threading.Thread(target=read_ahead, daemon=True)
            reader.start()
            # Report the frame being heard, not the one just written: what the device
            # still holds (its latency) is subtracted, mapped back through the cuts.
            lag = int(round(stream.latency * rate * (speed or 1)))
            written = collections.deque()  # (raw start, frames, source frames out before)
            out = 0
            while not job.isInterruptionRequested():
                item = chunks.get()
                if item is sentinel:
                    break
                i, raw = item
                data = output.fit(raw, channels)
                if stretch:
                    data = stretch.feed(data)
                if len(data):
                    stream.write(data * volume)
                written.append((i, len(raw), out))
                out += len(raw)
                heard = out - lag
                while len(written) > 1 and written[1][2] <= heard:
                    written.popleft()
                start, size, before = written[0]
                job.pos = start + min(size, max(0, heard - before))
                job.value.emit(job.pos)
            if job.isInterruptionRequested():
                break
            reader.join(timeout=1)
            if failure:
                raise failure[0]
            if repeat_from is None:
                return
            a = repeat_from


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sona")
        self.resize(1250, 765)
        self.p = self.idx = self.player = self.writer = self.scanner = self.ai = None
        self.events = []
        self.resume = None
        self.mode = "edit"
        self.token = 0
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 14, 22, 16)

        def row(parent):
            line = QHBoxLayout()
            line.setSpacing(6)
            parent.addLayout(line)
            return line

        def label(parent, text="", css=""):
            item = QLabel(text)
            item.setTextFormat(Qt.PlainText)
            if css:
                item.setStyleSheet(css)
            else:
                item.setObjectName("subtle")
            parent.addWidget(item)
            return item

        top = row(layout)
        self.logo = label(top)
        self.brand = label(top, "NARRACUT")
        self.brand.setObjectName("brand")
        top.addSpacing(15)
        self.title = label(top, "Studio", "font-size:14px;font-weight:500")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top.setStretchFactor(self.title, 1)
        self.openbtn = tool(top, "folder-open", "Abrir proyecto", self.folder)
        self.wavbtn = tool(top, "file-audio-2", "Abrir audio", self.audio)
        self.scanbtn = tool(
            top,
            "scan-line",
            "Analizar localmente",
            self.analyze,
            " Buscar repeticiones",
        )
        self.scanbtn.hide()
        tool(top, "undo-2", "Deshacer", lambda: self.history(True))
        tool(top, "redo-2", "Rehacer", lambda: self.history(False))
        top.addSpacing(8)
        self.theme = setting().value("theme", "auto")
        if self.theme not in MODES:
            self.theme = "auto"
        self.themebtn = tool(top, MODES[self.theme][0], "Tema", self.theme_menu)
        top.addSpacing(8)
        self.exp = tool(
            top,
            "download",
            "Exportar montaje",
            lambda: self.save(False),
            " Exportar",
            "outline",
        )
        split = self.split = QSplitter()
        layout.addSpacing(6)
        layout.addWidget(split, 1)
        self.rail = left = QWidget()
        left.setObjectName("rail")
        split.addWidget(left)
        side = QVBoxLayout(left)
        side.setContentsMargins(12, 14, 12, 10)
        head = row(side)
        label(head, "Revisión", "font-weight:600;font-size:17px")
        head.addStretch()
        self.count = label(head, "0 / 0")
        self.count.setObjectName("count")
        self.meter = QProgressBar()
        self.meter.setTextVisible(False)
        self.meter.setObjectName("meter")
        self.meter.setRange(0, 1)
        self.meter.setValue(0)
        side.addWidget(self.meter)
        side.addSpacing(5)
        self.tabs = []
        filters = row(side)
        filters.setSpacing(1)
        self.tab = 0
        for index, name in enumerate(["Todo", "Pendientes", "Prioridad", "Listos"]):
            btn = QPushButton(name)
            btn.setObjectName("mode")
            btn.setFocusPolicy(Qt.NoFocus)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setCheckable(True)
            btn.setChecked(index == 0)
            btn.clicked.connect(lambda _, n=index: self.set_filter(n))
            filters.addWidget(btn)
            self.tabs.append(btn)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Buscar en la narración")
        self.search.textChanged.connect(self.filter)
        self.search.returnPressed.connect(self.open_result)
        side.addWidget(self.search)
        self.items = QListWidget()
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items.setFocusPolicy(Qt.NoFocus)
        self.items.setSpacing(0)
        self.items.setItemDelegate(ReviewRow(self.items))
        self.items.setUniformItemSizes(True)
        self.items.setMouseTracking(True)
        self.items.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.empty = label(side, "Sin coincidencias")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.hide()
        self.items.currentRowChanged.connect(self.choose)
        self.items.itemDoubleClicked.connect(
            lambda item: self.choose(self.items.row(item))
        )
        side.addWidget(self.items)
        body = QWidget()
        split.addWidget(body)
        split.setStretchFactor(1, 1)
        split.setSizes([312, 880])
        right = QVBoxLayout(body)
        right.setContentsMargins(22, 8, 2, 8)
        right.setSpacing(12)
        header = row(right)
        tool(
            header,
            "panel-left",
            "Mostrar u ocultar revisiones",
            self.focus_mode,
        )
        self.kind = label(header)
        self.kind.setObjectName("kind")
        header.addStretch()
        self.astrabtn = tool(
            header,
            "sparkles",
            "Enviar la vista actual y el montaje a Astra 6.3",
            self.ask,
            " Astra 6.3",
            "ai",
        )
        self.note = label(
            right, "Abre una grabación o un proyecto.", "font-size:21px;font-weight:500"
        )
        self.note.setWordWrap(True)
        self.advice = label(right)
        self.advice.setObjectName("advice")
        self.advice.setWordWrap(True)
        right.addStretch(1)
        line = row(right)
        self.clock = label(line, "00:00:00.000")
        self.clock.setObjectName("clock")
        self.range = label(line)
        line.addStretch()
        self.hint = tool(line, "headphones", "Escuchar similitud acústica", self.match)

        tool(
            line,
            "sliders-horizontal",
            "Precisión en muestras",
            lambda: self.fine.setVisible(self.fine.isHidden()),
        )
        line.addSpacing(12)
        for name, title, factor, shift in [
            ("chevron-left", "Anterior", 1, -0.7),
            ("zoom-out", "Alejar", 2, 0),
            ("zoom-in", "Acercar", 0.5, 0),
            ("chevron-right", "Siguiente", 1, 0.7),
        ]:
            tool(line, name, title, lambda f=factor, s=shift: self.zoom(f, s))
        self.fitbtn = tool(
            line, "maximize", "Ver toda la grabación o volver · F", self.fit
        )
        self.fitbtn.setCheckable(True)
        self.previous_view = None
        self.indexer = None
        self.wave = Wave()
        self.wave.setFocusPolicy(Qt.StrongFocus)
        self.wave.selected.connect(self.seek_selection)
        self.wave.zoomed.connect(self.wheel_zoom)
        self.wave.focused.connect(self.focus_frame)
        self.wave.flipped.connect(self.flip)
        right.addWidget(self.wave, 8)
        self.seek = Navigator(self.wave)
        self.seek.moved.connect(self.move)
        self.seek.priority.connect(self.jump_priority)
        right.addWidget(self.seek)
        self.fine = QWidget()
        fine = QHBoxLayout(self.fine)
        self.inputs = []
        for title in ["Inicio", "Fin"]:
            label(fine, title)
            spin = QSpinBox()
            spin.setMinimumWidth(130)
            spin.valueChanged.connect(self.input)
            self.inputs.append(spin)
            fine.addWidget(spin)
        self.info = label(fine)
        tool(fine, "download", "Exportar selección", lambda: self.save(True))
        right.addWidget(self.fine)
        self.fine.hide()
        right.addStretch(1)
        bar = row(right)
        self.raw = QPushButton("A   Crudo")
        self.editbtn = QPushButton("B   Montaje")
        for btn, m in [(self.raw, "raw"), (self.editbtn, "edit")]:
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(lambda _, mode=m: self.listen(mode))
            bar.addWidget(btn)
        self.editbtn.setChecked(True)
        bar.addStretch()
        tool(bar, "skip-back", "Aviso anterior", self.back)
        self.transport = tool(
            bar, "play", "Reproducir o pausar · Espacio", self.toggle, "", "primary", 22
        )
        tool(bar, "skip-forward", "Saltar aviso", self.next)
        bar.addStretch()
        self.done = tool(
            bar,
            "check",
            "Confirmar y avanzar · Intro",
            self.confirm,
            " Confirmar",
            "confirm",
        )
        strip = QWidget()
        strip.setObjectName("strip")
        layout.addWidget(strip)
        foot = QHBoxLayout(strip)
        foot.setContentsMargins(12, 7, 10, 7)
        foot.setSpacing(6)
        self.state = label(foot, "●  EN ESPERA")
        self.state.setMinimumWidth(112)
        self.status = label(foot)
        self.status.setObjectName("status")
        self.status.setMinimumWidth(60)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        foot.setStretch(1, 1)
        self.prev_cut = tool(
            foot, "chevron-left", "Corte anterior · [", lambda: self.jump(-1)
        )
        self.next_cut = tool(
            foot, "chevron-right", "Corte siguiente · ]", lambda: self.jump(1)
        )
        foot.addSpacing(10)
        self.cut = tool(
            foot,
            "scissors",
            "Cortar la selección · X",
            lambda: self.edit(False),
            " Cortar    X",
            "cut",
        )
        self.restore = tool(
            foot,
            "rotate-ccw",
            "Recuperar la selección · R",
            lambda: self.edit(True),
            " Recuperar    R",
            "restore",
        )
        self.set_theme(self.theme, False)
        QApplication.styleHints().colorSchemeChanged.connect(self.scheme_changed)
        self.update_strip()
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.progress.hide()
        self.exp.setEnabled(False)
        self.split.setEnabled(False)
        for key, fn in [
            ("Space", self.toggle),
            ("Ctrl+\\", self.focus_mode),
            ("F", self.fit),
            ("Z", self.focus_selection),
            ("[", lambda: self.jump(-1)),
            ("]", lambda: self.jump(1)),
            ("A", lambda: self.listen("raw")),
            ("B", lambda: self.listen("edit")),
            ("R", lambda: self.edit(True)),
            ("X", lambda: self.edit(False)),
            ("Ctrl+Z", lambda: self.history(True)),
            ("Ctrl+Shift+Z", lambda: self.history(False)),
            ("Return", self.confirm),
            ("Escape", self.stop),
            ("Ctrl+E", lambda: self.save(True)),
        ]:
            action = QShortcut(QKeySequence(key), self)
            action.setAutoRepeat(False)
            if key == "Return":
                action.activated.connect(
                    lambda: (
                        self.open_result() if self.search.hasFocus() else self.confirm()
                    )
                )
            else:
                action.activated.connect(fn)

    def scheme_changed(self, scheme):
        if self.theme == "auto":
            self.set_theme("auto", False)

    def set_theme(self, mode, persist=True):
        self.theme = mode
        if persist:
            setting().setValue("theme", mode)
        glyph(self.themebtn, MODES[mode][0])
        self.themebtn.setToolTip("Tema · " + MODES[mode][1])
        apply_theme(QApplication.instance(), mode)
        self.logo.setPixmap(icon("audio-lines", C["accent"]).pixmap(26, 26))
        if hasattr(self, "search_action"):
            self.search_action.setIcon(icon("search", C["muted"]))
        else:
            self.search_action = self.search.addAction(
                icon("search", C["muted"]), QLineEdit.LeadingPosition
            )
        if self.p:
            previous = self.status.text()
            self.update_strip()
            self.status.setText(previous)

    def theme_menu(self):
        menu = QMenu(self)
        for mode, (name, title) in MODES.items():
            action = menu.addAction(icon(name, C["ink"]), title)
            action.setCheckable(True)
            action.setChecked(mode == self.theme)
            action.triggered.connect(lambda checked, m=mode: self.set_theme(m))
        menu.exec(self.themebtn.mapToGlobal(self.themebtn.rect().bottomLeft()))
        menu.deleteLater()

    def open_result(self):
        for i in range(self.items.count()):
            if not self.items.item(i).isHidden():
                if self.idx == i:
                    self.choose(i)
                else:
                    self.items.setCurrentRow(i)
                return

    def jump_priority(self, i):
        if not self.p or not 0 <= i < len(self.p.queue):
            return
        if self.items.item(i).isHidden():
            self.search.clear()
            self.set_filter(0)
        if self.idx == i:
            self.choose(i)
        else:
            self.items.setCurrentRow(i)

    def focus_mode(self):
        self.rail.setVisible(self.rail.isHidden())
        self.wave.setFocus()

    def set_filter(self, index):
        self.tab = index
        for i, btn in enumerate(self.tabs):
            btn.setChecked(i == index)
        self.filter()
        if self.p and self.idx is not None and self.items.item(self.idx).isHidden():
            first = next(
                (
                    i
                    for i in range(self.items.count())
                    if not self.items.item(i).isHidden()
                ),
                None,
            )
            if first is not None:
                self.items.setCurrentRow(first)

    def back(self):
        if self.idx is None:
            return
        for i in range(self.idx - 1, -1, -1):
            if not self.items.item(i).isHidden():
                self.items.setCurrentRow(i)
                return

    def seek_selection(self, a, b):
        self.stop()
        self.search.clearFocus()
        self.wave.setFocus()
        self.select(a, b)

    def update_advice(self):
        self.token += 1
        w = self.wave
        self.advice.clear()
        if (
            self.idx is not None
            and w.left <= w.mark < w.right
            and w.right - w.left <= self.p.rate * 40
        ):
            a, b, reason, _ = self.p.queue[self.idx]
            self.learned = memory.examples(self.p, a, b, reason)
            if (
                astra.has_cache()
                and w.right - w.left <= self.p.rate * 10
                and not self.player
            ):
                cached = astra.review(
                    self.p, w.left, w.right, a, reason, self.learned, cache_only=True
                )
                if cached:
                    self.advice.setText(
                        "Astra · "
                        + cached["accion"].capitalize()
                        + "    "
                        + cached["motivo"]
                    )
                    self.advice.show()
                    return
            tip = astra.nearby(self.events, w.left, w.right, a)
            if tip:
                self.advice.setText("Astra · Crudo   " + tip)
            elif self.learned:
                self.advice.setText(
                    "Tus decisiones similares   ·   "
                    + ", ".join(e.split(": ")[-1] for e in self.learned)
                )
        self.advice.setVisible(bool(self.advice.text()))

    def ask(self):
        if self.ai or not self.p:
            return
        from copy import copy

        p = copy(self.p)
        w = self.wave
        left, right = w.left, w.right
        if right - left > 40 * p.rate:
            return self.error(
                "Acerca la onda a 40 segundos o menos para consultar a Astra."
            )
        anchor = w.selection[0]
        reason = "libre"
        if self.idx is not None and left <= w.mark < right:
            anchor, _, reason, _ = p.queue[self.idx]
        if not left <= anchor < right:
            anchor = (left + right) // 2
        if right - left < p.rate // 2:
            return self.error("Amplía el contexto antes de escuchar.")
        end = p.queue[self.idx][1] if reason != "libre" else anchor
        examples = memory.examples(p, anchor, end, reason)
        self.answer = None
        self.asked = self.token

        def run(job):
            self.answer = astra.review(p, left, right, anchor, reason, examples)

        self.ai = Job(run)
        self.ai.error.connect(self.error)
        self.ai.finished.connect(self.answered)
        self.astrabtn.setText(" Escuchando…")
        self.astrabtn.setEnabled(False)
        self.ai.start()

    def answered(self):
        self.ai = None
        self.astrabtn.setText(" Astra 6.3")
        self.astrabtn.setEnabled(self.wave.right - self.wave.left <= 40 * self.p.rate)
        if self.answer and self.asked == self.token:
            self.advice.setText(
                "Astra · "
                + self.answer["accion"].capitalize()
                + "    "
                + self.answer["motivo"]
            )
            self.advice.show()

    def error(self, s):
        QMessageBox.warning(self, "NarraCut", str(s))

    def folder(self):
        self.load(QFileDialog.getExistingDirectory(self, "Carpeta del proyecto"))

    def audio(self):
        self.load(self.pick())

    def pick(self):
        return QFileDialog.getOpenFileName(
            self, "Abrir fuente local", "", "Audio (*.wav *.flac *.aif *.aiff *.mp3)"
        )[0]

    def load(self, path):
        if not path:
            return
        self.stop()
        try:
            p = Project(path, self.pick)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            sd.PortAudioError,
        ) as exc:
            return self.error(exc)
        self.cancel_index()
        self.previous_view = None
        self.p = p
        self.mode = "edit"
        self.editbtn.setChecked(True)
        self.raw.setChecked(False)
        self.token += 1
        self.events = astra.previous(p)
        self.done.setEnabled(bool(p.queue))
        self.advice.hide()
        self.kind.clear()
        self.scanbtn.setVisible(p.manual and not p.queue)
        self.split.setEnabled(True)
        self.exp.setEnabled(True)
        self.idx = None
        self.cuts = []
        self.items.clear()
        for spin in self.inputs:
            spin.setMaximum(min(2147483647, p.total))
        self.items.addItems([""] * len(p.queue))
        self.refresh()
        self.search.clear()
        self.rail.setVisible(bool(p.queue))
        if not p.queue:
            self.done.setEnabled(False)
        self.set_filter(0)
        if p.queue:
            self.items.setCurrentRow(
                next((i for i in range(len(p.queue)) if str(i) not in p.checked), 0)
            )
        else:
            self.note.setText(
                "Edición libre · Arrastra en la onda para elegir un intervalo."
            )
            self.wave.setFocus()
            self.wave.mark = None
            self.select(0, 0)
            self.view(0, p.rate * 8)
        self.update_strip()
        self.seek.percent = 0
        self.indexer = Indexer(p)
        self.indexer.progress.connect(self.index_progress)
        self.indexer.finished.connect(self.index_ready)
        self.indexer.start()

    def cancel_index(self):
        if self.indexer:
            self.indexer.requestInterruption()
            self.indexer.wait()
            self.indexer = None

    def index_progress(self, n):
        if self.indexer and self.sender() == self.indexer:
            self.seek.percent = n
            self.seek.update()

    def index_ready(self):
        if not self.indexer or self.sender() != self.indexer:
            return
        self.wave.index = self.indexer.result
        if self.indexer.error:
            self.seek.percent = -1
            self.status.setText(self.indexer.error)
        self.wave.cache = None
        self.wave.update()
        self.seek.update()
        self.indexer = None

    def update_strip(self):
        p = self.p
        if not p:
            for btn in (self.cut, self.restore, self.prev_cut, self.next_cut):
                btn.setEnabled(False)
            return
        a, b = self.wave.selection
        n = max(0, b - a)
        kept = duration(p.spans, b) - duration(p.spans, a) if n else 0
        self.cut.setEnabled(kept > 0)
        self.restore.setEnabled(kept < n)
        if not n:
            title, color = "SELECCIÓN", C["muted"]
            hint = "Arrastra para cortar  ·  Pulsa + para recuperar"
        else:
            title, color = (
                ("CORTADO", C["cut"])
                if not kept
                else (("EN MONTAJE", C["good"]) if kept == n else ("MIXTO", C["cut"]))
            )
            hint = f"{stamp(a / p.rate)}  →  {stamp(b / p.rate)}     /     {n / p.rate:.3f} s"
        self.state.setStyleSheet(
            f"font-family:{MONO};font-size:12px;font-weight:600;color:{color}"
        )
        self.state.setText("●  " + title)
        self.status.setText(hint)
        self.status.setToolTip(hint)
        for btn in (self.prev_cut, self.next_cut):
            btn.setEnabled(bool(self.cuts))

    def jump(self, direction):
        if not self.p or not self.cuts:
            return
        a = self.wave.selection[0]
        options = self.cuts if direction > 0 else self.cuts[::-1]
        x, y = next(((x, y) for x, y in options if (x - a) * direction > 0), options[0])
        self.seek_selection(x, y)
        self.view((x + y) // 2, max(4 * self.p.rate, y - x + 2 * self.p.rate))

    def flip(self, a, b, keep):
        self.seek_selection(a, b)
        self.edit(keep)

    def refresh(self):
        p = self.p
        self.cuts = [(x, y) for x, y, k in fragments(p) if not k]
        self.title.setText(p.source.stem)
        self.title.setToolTip(str(p.source))
        self.range.setText(
            "  crudo   ·   "
            + stamp(duration(p.spans, p.total) / p.rate)[:-4]
            + " montaje"
        )
        self.count.setText(f"{len(p.checked)} / {len(p.queue)}")
        self.meter.setRange(0, max(1, len(p.queue)))
        self.meter.setValue(len(p.checked))
        self.meter.setToolTip(f"{len(p.queue) - len(p.checked)} pendientes")
        self.done.setEnabled(bool(p.queue))
        for i, (a, b, reason, text) in enumerate(p.queue):
            item = self.items.item(i)
            item.setText(
                ("✓  " if str(i) in p.checked else "")
                + stamp(a / p.rate)
                + "   "
                + LABELS.get(reason, reason)
                + "\n"
                + text[:62]
            )
            item.setToolTip(text)
            item.setData(
                Qt.UserRole,
                (
                    stamp(a / p.rate)[:-4],
                    LABELS.get(reason, reason),
                    text.split("  ", 1)[-1],
                    reason == "editorial",
                    str(i) in p.checked,
                ),
            )
        self.filter()
        self.wave.update()

    def filter(self):
        if not self.p:
            return
        query = self.search.text().strip().casefold()
        visible = 0
        for i, entry in enumerate(self.p.queue):
            item = self.items.item(i)
            checked = str(i) in self.p.checked
            show = (True, not checked, entry[2] == "editorial", checked)[self.tab]
            show = show and query in (item.text() + entry[-1]).casefold()
            item.setHidden(not show)
            visible += int(show)
        self.empty.setVisible(visible == 0)
        self.empty.setText(
            "Sin coincidencias"
            if query
            else [
                "Sin avisos",
                "Todo revisado",
                "Sin prioridades",
                "Aún no hay revisiones",
            ][self.tab]
        )
        self.items.setVisible(bool(visible))
        if self.idx is not None:
            self.update_done()
        if not visible:
            self.empty.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

    def choose(self, i):
        if i < 0:
            return
        self.stop()
        self.idx = i
        a, b, reason, text = self.p.queue[i]
        self.kind.setText(f"{i + 1:03}  /  {LABELS.get(reason, reason).upper()}")
        self.note.setText(text.split("  ", 1)[-1])
        self.wave.setFocus()
        self.wave.mark = a
        self.select(a, b)
        self.view((a + b) // 2, max(self.p.rate * 8, b - a + self.p.rate * 4))

    def next(self):
        if not self.p:
            return
        count = len(self.p.queue)
        for offset in range(1, count + 1):
            i = ((self.idx or 0) + offset) % count
            if not self.items.item(i).isHidden() and (
                self.tab == 3 or str(i) not in self.p.checked
            ):
                self.items.setCurrentRow(i)
                return
        self.status.setText("No quedan pendientes con el filtro actual.")

    def view(self, center, width):
        w = self.wave
        w.load(self.p, center, width)
        self.fitbtn.setChecked(w.right - w.left == self.p.total)
        if w.right - w.left > 40 * self.p.rate:
            self.status.setText(
                "F   Volver    ·    Doble clic   Acercar    ·    Z   Selección"
                if w.right - w.left == self.p.total
                else "F   Ver todo    ·    Z   Ampliar selección"
            )
        else:
            self.update_strip()
        self.seek.update()
        self.astrabtn.setEnabled(
            self.ai is None and w.right - w.left <= 40 * self.p.rate
        )
        self.astrabtn.setToolTip(
            "Acerca a 40 s o menos"
            if w.right - w.left > 40 * self.p.rate
            else "Enviar el fragmento visible a Astra"
        )
        self.hint.setVisible(bool(w.match))
        self.update_done()
        self.update_advice()

    def update_done(self):
        w = self.wave
        reviewed = self.idx is not None and str(self.idx) in self.p.checked
        self.done.setText(" Reabrir" if reviewed else " Confirmar")
        glyph(self.done, "rotate-ccw" if reviewed else "check")
        self.done.setToolTip(
            "Devolver a pendientes · Intro"
            if reviewed
            else "Confirmar y avanzar · Intro"
        )
        self.done.setAccessibleName(self.done.toolTip())
        self.done.setEnabled(
            self.idx is not None
            and not self.items.item(self.idx).isHidden()
            and w.mark is not None
            and w.left <= w.mark < w.right
        )

    def match(self):
        w = self.wave
        if w.match:
            a, b = w.match
            self.listen(
                "raw",
                (
                    max(0, w.left + a - self.p.rate // 2),
                    min(self.p.total, w.left + b + round(0.74 * self.p.rate)),
                ),
            )

    def move(self, n):
        if not self.p:
            return
        pos = min(self.p.total - 1, max(0, n))
        size = self.wave.right - self.wave.left
        if size == self.p.total:
            self.focus_frame(pos)
        else:
            self.view(pos, size)

    def fit(self):
        if not self.p:
            return
        w = self.wave
        if w.right - w.left == self.p.total:
            if self.previous_view:
                self.view(*self.previous_view)
            else:
                self.focus_selection()
        else:
            self.previous_view = ((w.left + w.right) // 2, w.right - w.left)
            self.view(self.p.total // 2, self.p.total)

    def focus_frame(self, t):
        self.seek_selection(t, t)
        self.view(t, self.p.rate * 8)

    def focus_selection(self):
        if not self.p:
            return
        a, b = self.wave.selection
        self.view((a + b) // 2, round((b - a) * 1.25) if b > a else self.p.rate * 8)

    def wheel_zoom(self, factor, ratio):
        w = self.wave
        size = w.right - w.left
        width = min(self.p.total, max(64, round(size * factor)))
        if width == size:
            return
        if width == self.p.total:
            self.previous_view = ((w.left + w.right) // 2, size)
        center = w.left + round((size - width) * ratio) + width // 2
        self.view(center, width)

    def zoom(self, factor, shift=0):
        if not self.p:
            return
        w = self.wave
        size = w.right - w.left
        a, b = w.selection
        center = (a + b) // 2
        if shift or not w.left <= center <= w.right:
            center = (w.left + w.right) // 2
        self.view(center + round(size * shift), round(size * factor))

    def select(self, a, b):
        for spin, value in zip(self.inputs, (a, b)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.input()

    def input(self):
        if not self.p:
            return
        a, b = self.wave.selection = tuple(s.value() for s in self.inputs)
        if self.resume:
            self.stop()
        self.clock.setText(stamp(a / self.p.rate))
        self.info.setText(f"muestras   ·   {(b - a) / self.p.rate:.4f} s")
        self.update_strip()
        self.seek.update()
        self.wave.update()

    def edit(self, keep):
        if not self.p:
            return
        if not (self.restore if keep else self.cut).isEnabled():
            return
        self.stop()
        try:
            a, b = self.wave.selection
            whole_gap = keep and (a, b) in self.cuts
            self.p.change(a, b, keep)
            self.wave.restored = (a, b) if whole_gap else None
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            sd.PortAudioError,
        ) as exc:
            return self.error(exc)
        self.changed()

    def confirm(self):
        if self.idx is None or not self.done.isEnabled():
            return
        a, b, _r, _t = self.p.queue[self.idx]
        if not self.wave.left <= a < self.wave.right:
            return self.error("Vuelve al aviso antes de confirmarlo.")
        try:
            reopen = str(self.idx) in self.p.checked
            if reopen:
                self.p.reopen(self.idx)
            else:
                self.p.change(a, b, index=self.idx)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            sd.PortAudioError,
        ) as exc:
            return self.error(exc)
        self.changed()
        if not reopen or self.tab == 3:
            self.next()

    def history(self, back):
        if not self.p:
            return
        self.stop()
        try:
            self.p.history(back)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            sd.PortAudioError,
        ) as exc:
            return self.error(exc)
        self.changed()

    def changed(self):
        self.refresh()
        self.wave.rebuild()
        self.seek.update()
        self.update_done()
        self.update_strip()
        try:
            memory.sync(self.p)
            self.update_advice()
        except (OSError, ValueError) as exc:
            self.status.setText("Edición guardada. Aprendizaje pendiente · " + str(exc))

    def stop(self):
        if self.player:
            self.player.requestInterruption()
            self.player.wait()
            self.player = None
        self.resume = None
        glyph(self.transport, "play")
        self.cursor(None)

    def cursor(self, i):
        self.wave.cursor = i
        self.wave.update()
        self.seek.update()
        if self.p and hasattr(self.wave, "selection"):
            self.clock.setText(
                stamp((i if i is not None else self.wave.selection[0]) / self.p.rate)
            )

    def toggle(self):
        if not self.p:
            return
        if self.player and self.player.isRunning():
            job = self.player
            job.requestInterruption()
            job.wait()
            self.player = None
            self.resume = (job.pos, job.end)
            self.cursor(job.pos)
            glyph(self.transport, "play")
            return
        a = self.wave.selection[0]
        if not self.wave.left <= a < self.wave.right:
            a = self.wave.left
        self.listen(self.mode, self.resume or (a, self.p.total))

    def listen(self, mode, region=None):
        if not self.p:
            return
        self.stop()
        self.mode = mode
        self.raw.setChecked(mode == "raw")
        self.editbtn.setChecked(mode == "edit")
        p = self.p
        a, b = region or (self.wave.left, self.wave.right)
        spans = [(0, p.total)] if mode == "raw" else p.spans
        if duration(spans, b) <= duration(spans, a):
            return self.status.setText("No queda audio en este intervalo.")
        job = self.player = Job(
            lambda j: play(
                j,
                p.source,
                p.rate,
                spans,
                a,
                b,
                breaths=() if mode == "raw" else p.breaths,
            )
        )
        job.pos = a
        job.end = b
        job.value.connect(self.advance)
        job.error.connect(self.error)
        job.finished.connect(self.finish_play)
        glyph(self.transport, "pause")
        job.start()

    def advance(self, i):
        if self.player and self.sender() == self.player:
            w = self.wave
            if not w.left <= i <= w.right:
                self.view(i, max(self.p.rate, w.right - w.left))
            self.cursor(i)

    def finish_play(self):
        if self.player and self.sender() == self.player:
            self.stop()

    def analyze(self):
        if self.scanner:
            self.scanner.requestInterruption()
            return
        self.results = None

        def run(job):
            self.results = scan(
                self.p.source, job.value.emit, job.isInterruptionRequested
            )

        self.scanner = Job(run)
        self.scanner.value.connect(self.progress.setValue)
        self.scanner.error.connect(self.error)
        self.scanner.finished.connect(self.analyzed)
        for button in (self.openbtn, self.wavbtn, self.exp):
            button.setEnabled(False)
        self.scanbtn.setText("Cancelar análisis")
        self.progress.setValue(0)
        self.progress.show()
        self.scanner.start()

    def analyzed(self):
        self.progress.hide()
        self.scanner = None
        self.scanbtn.setText("Buscar repeticiones")
        for button in (self.openbtn, self.wavbtn, self.exp):
            button.setEnabled(True)
        if self.results is None:
            return
        p = self.p
        p.queue = self.results
        try:
            p.commit(p.spans, p.checked)
        except (OSError, ValueError) as exc:
            p.queue = []
            return self.error(exc)
        self.status.setText(
            f"{len(p.queue)} posibles repeticiones. No se aplicaron cortes."
        )
        if p.queue:
            self.scanbtn.hide()
            self.rail.show()
            self.items.addItems([""] * len(p.queue))
            self.search.clear()
            self.set_filter(0)
            self.refresh()
            self.items.setCurrentRow(0)

    def save(self, selection):
        if self.scanner:
            return self.error("Espera o cancela el análisis antes de exportar.")
        if self.writer or not self.p:
            return
        p = self.p
        a, b = self.wave.selection if selection else (0, p.total)
        if b <= a:
            return self.error("Selecciona audio para exportar.")
        name, fmt = QFileDialog.getSaveFileName(
            self,
            f"Exportar sin masterizar · {len(p.queue) - len(p.checked)} pendientes",
            "",
            "MP3 ligero (*.mp3);;WAV (*.wav);;FLAC (*.flac)",
        )
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() not in (".wav", ".flac", ".mp3"):
            path = Path(
                name
                + (
                    ".mp3"
                    if fmt.startswith("MP3")
                    else ".flac"
                    if fmt.startswith("FLAC")
                    else ".wav"
                )
            )
        if path.exists():
            return self.error(
                "Elige un nombre nuevo para proteger los archivos existentes."
            )
        spans = p.spans
        self.writer = Job(
            lambda j: export(p.source, spans, a, b, path, j.value.emit, p.breaths)
        )
        self.writer.value.connect(self.progress.setValue)
        self.writer.error.connect(self.failed)
        self.writer.finished.connect(self.saved)
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText("Exportando   ·   " + str(path))
        self.output = path
        for item in (self.openbtn, self.wavbtn, self.exp, self.scanbtn):
            item.setEnabled(False)
        self.writer.start()

    def failed(self, msg):
        self.output = None
        self.error(msg)

    def saved(self):
        self.status.setText(
            "Exportado   ·   " + str(self.output)
            if self.output
            else "Error al exportar"
        )
        self.progress.hide()
        self.writer = None
        for item in (self.openbtn, self.wavbtn, self.exp, self.scanbtn):
            item.setEnabled(True)

    def closeEvent(self, e):
        if not self.writer and not self.ai:
            self.cancel_index()
        self.stop()
        if self.scanner:
            self.scanner.requestInterruption()
            self.scanner.wait()
        if self.ai:
            e.ignore()
            self.status.setText("Espera a que termine Astra antes de cerrar.")
            return
        if self.writer:
            e.ignore()
            self.status.setText("Espera a que termine la exportación antes de cerrar.")


def main():
    app = QApplication(sys.argv)
    style(app)
    win = Studio()
    win.show()
    if len(sys.argv) > 1:
        win.load(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
