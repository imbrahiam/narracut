"""Fixed-memory audio reads for the overview and wide timeline views."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget

from .controls import C

STEP = 512
CACHE = Path.home() / ".narracut" / "studio" / "peaks"


def index_audio(project, cancelled, progress):
    size = (project.total + STEP - 1) // STEP
    file = CACHE / (project.key + ".peaks")
    if file.exists() and file.stat().st_size == size * 4:
        return np.fromfile(file, dtype="<u2").reshape(size, 2) / np.float32(65535)
    result = np.empty((size, 2), dtype=np.float32)
    last = -1
    with sf.SoundFile(project.source) as f:
        for start in range(0, size, 1024):
            if cancelled():
                return None
            data = f.read(1024 * STEP, dtype="float32", always_2d=True)
            if len(data) != min(1024 * STEP, project.total - start * STEP):
                raise ValueError("Fuente incompleta")
            if len(data) % STEP:
                data = np.pad(data, ((0, STEP - len(data) % STEP), (0, 0)))
            groups = np.abs(data.reshape(-1, STEP * f.channels))
            result[start : start + len(groups), 0] = groups.max(axis=1)
            result[start : start + len(groups), 1] = np.sqrt(
                (groups * groups).mean(axis=1)
            )
            pct = (start + len(groups)) * 100 // size
            if pct != last:
                progress(pct)
                last = pct
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            (np.clip(result, 0, 1) * 65535).round().astype("<u2").tofile(tmp)
        os.replace(tmp.name, file)
    except OSError:
        pass  # The in-memory overview still works without a writable cache.
    return result


def envelope(index, left, right, w):
    start = left // STEP
    end = (right + STEP - 1) // STEP
    chunk = index[start:end]
    bins = ((left + np.arange(w, dtype=np.int64) * (right - left) // w) // STEP) - start
    peak = np.maximum.reduceat(chunk[:, 0], bins)
    power = np.add.reduceat(chunk[:, 1] ** 2, bins)
    return np.column_stack(
        (peak, np.sqrt(power / np.maximum(1, np.diff(bins, append=len(chunk)))))
    )


class Indexer(QThread):
    progress = Signal(int)

    def __init__(self, p):
        super().__init__()
        self.p = p
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = index_audio(
                self.p, self.isInterruptionRequested, self.progress.emit
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self.error = str(exc)


class Navigator(QWidget):
    moved = Signal(int)
    priority = Signal(int)

    def __init__(self, wave):
        super().__init__()
        self.wave = wave
        self.setFixedHeight(42)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Arrastra para recorrer la grabación · F para ver todo")
        self.percent = 0
        self.key = None
        self.offset = 0
        self.setMouseTracking(True)
        self.pins = []
        self.drag = False

    def frame(self, e):
        return round(self.wave.p.total * e.position().x() / self.width())

    def marker(self, e):
        if e.position().y() > 14:
            return None
        nearest = min(
            self.pins, key=lambda pin: abs(pin[0] - e.position().x()), default=None
        )
        if nearest and abs(nearest[0] - e.position().x()) < 7:
            return nearest[1]
        return None

    def mousePressEvent(self, e):
        w = self.wave
        if not w.p:
            return
        i = self.marker(e)
        if i is not None:
            self.priority.emit(i)
            return
        self.drag = True
        t = self.frame(e)
        self.offset = (
            (w.left + w.right) // 2 - t
            if w.left <= t < w.right and w.right - w.left < w.p.total
            else 0
        )
        self.setCursor(Qt.ClosedHandCursor)
        self.moved.emit(t + self.offset)

    def mouseMoveEvent(self, e):
        if not self.wave.p:
            return
        if not e.buttons():
            i = self.marker(e)
            self.setCursor(
                Qt.PointingHandCursor if i is not None else Qt.OpenHandCursor
            )
            self.setToolTip(
                self.wave.p.queue[i][-1]
                if i is not None
                else "Arrastra para recorrer la grabación · F para ver todo"
            )
        if self.drag and e.buttons() & Qt.LeftButton:
            self.moved.emit(self.frame(e) + self.offset)

    def mouseReleaseEvent(self, e):
        self.drag = False
        self.setCursor(Qt.OpenHandCursor)

    def paintEvent(self, e):
        w = self.wave
        if not w.p:
            return
        q = QPainter(self)
        width = self.width()
        q.fillRect(self.rect(), QColor(C["canvas"]))
        if w.index is None:
            q.setPen(QColor(C["muted"]))
            q.drawText(
                self.rect(),
                Qt.AlignCenter,
                f"Preparando onda   {self.percent} %"
                if self.percent >= 0
                else "Onda general no disponible",
            )
        else:
            q.setPen(QColor(C["shadow"]))
            if self.key != (w.p.key, width):
                self.key = (w.p.key, width)
                self.heights = np.clip(
                    envelope(w.index, 0, w.p.total, width)[:, 1] * 130, 1, 17
                ).astype(int)
            for i, h in enumerate(self.heights):
                h = int(h)
                q.drawLine(i, 21 - h, i, 21 + h)
        x = round(width * w.left / w.p.total)
        end = round(width * w.right / w.p.total)
        span = max(4, end - x)
        x = min(x, width - span)
        q.fillRect(x, 1, span, 40, QColor("#224e9add"))
        q.setPen(QColor(C["wave"]))
        q.drawRect(x, 1, span - 1, 39)
        pos = w.cursor if w.cursor is not None else w.selection[0]
        x = min(width - 1, round(width * pos / w.p.total))
        q.setPen(QColor(C["accent"]))
        q.drawLine(x, 1, x, 40)
        self.pins = []
        for i, (t, _, reason, _) in enumerate(w.p.queue):
            if reason != "editorial":
                continue
            x = round(width * t / w.p.total)
            self.pins.append((x, i))
            colour = QColor(C["good" if str(i) in w.p.checked else "accent"])
            q.fillRect(x - 1, 0, 2, 13, colour)
            q.fillRect(x - 1, 0, 8, 6, colour)
