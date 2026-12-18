import sys

import numpy as np
import soundfile as sf
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .acoustic import repetition
from .controls import MONO, C
from .engine import fragments
from .overview import envelope


def stamp(t):
    ms = round(t * 1000)
    return (
        f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}.{ms % 1000:03}"
    )


class Wave(QWidget):
    selected = Signal(int, int)
    zoomed = Signal(float, float)
    focused = Signal(int)
    flipped = Signal(int, int, bool)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(205)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.targets = []
        self.p = None
        self.index = None
        self.cursor = None
        self.mark = None
        self.restored = None

    def load(self, p, center, width):
        if self.p is not p:
            self.restored = None
            self.index = None
        self.p = p
        width = min(max(64, width), p.total)
        self.left = min(p.total - width, max(0, center - width // 2))
        self.right = self.left + width
        self.data = None
        self.match = None
        if width <= p.rate * 16:
            with sf.SoundFile(p.source) as f:
                f.seek(self.left)
                self.data = f.read(width, dtype="float32", always_2d=True)
            self.match = repetition(self.data, p.rate)
        self.parts = []
        self.targets = []
        self.rebuild()
        self.cache = None
        self.update()

    def rebuild(self):
        self.parts = [
            (a, b, k)
            for a, b, k in fragments(self.p)
            if b > self.left and a < self.right
        ]
        if self.restored:
            a, b = self.restored
            if any(x < b and y > a for x, y, k in self.parts):
                self.restored = None
            elif a < self.right and b > self.left:
                self.parts.append((a, b, True))
        self.targets = []
        self.update()

    def x(self, t):
        return round((t - self.left) * self.width() / (self.right - self.left))

    def wheelEvent(self, e):
        if self.p and e.angleDelta().y():
            self.zoomed.emit(
                2 ** (-max(-240, min(240, e.angleDelta().y())) / 240),
                e.position().x() / self.width(),
            )

    def mouseDoubleClickEvent(self, e):
        if (
            self.p
            and e.button() == Qt.LeftButton
            and e.position().y() < self.height() - 32
        ):
            self.focused.emit(self.frame(e))

    def target(self, e):
        return next(
            (
                (a, b, kept)
                for rect, a, b, kept in self.targets
                if rect.contains(e.position().toPoint())
            ),
            None,
        )

    def mousePressEvent(self, e):
        if not self.p or e.button() != Qt.LeftButton:
            return
        self.pressed = self.target(e)
        self.anchor = self.frame(e)
        self.dragged = False
        if self.pressed:
            return
        # Keep a click inside a shaded interval sample-accurate even at low zoom.
        for a, b, _ in self.parts:
            if a <= self.anchor < b and self.x(b) - self.x(a) >= 4:
                self.selected.emit(a, b)
                return
        self.selected.emit(self.anchor, self.anchor)

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or not hasattr(self, "anchor"):
            return
        if self.pressed and self.target(e) == self.pressed:
            a, b, kept = self.pressed
            self.flipped.emit(a, b, not kept)
        elif self.dragged:
            self.selected.emit(*sorted((self.anchor, self.frame(e))))
        del self.anchor

    def frame(self, e):
        return self.left + round(
            (self.right - self.left) * max(0, min(1, e.position().x() / self.width()))
        )

    def mouseMoveEvent(self, e):
        hit = self.target(e)
        self.setCursor(Qt.PointingHandCursor if hit else Qt.CrossCursor)
        if hit:
            a, b, kept = hit
            self.setToolTip(
                ("Cortar" if kept else "Recuperar")
                + f" · {(b - a) / self.p.rate:.3f} s"
            )
        else:
            self.setToolTip("")
        if self.p and e.buttons() and hasattr(self, "anchor") and not self.pressed:
            self.dragged = True
            self.selected.emit(*sorted((self.anchor, self.frame(e))))

    def draw_lane(self, q, w, h):
        q.fillRect(0, h - 32, w, 32, QColor(C["canvas"]))
        q.setFont(QFont("Menlo" if sys.platform == "darwin" else "Consolas", 10))
        self.targets = []
        for a, b, kept in self.parts:
            x = max(0, self.x(a))
            y = min(w, self.x(b))
            if y <= x or (y - x < 3 and self.data is None):
                continue
            color = C["good"] if kept else C["cut"]
            q.fillRect(
                x, 33, max(1, y - x), h - 65, QColor(C["goodbg"] if kept else C["gap"])
            )
            if y - x < 13:
                q.fillRect(
                    x, h - 25, y - x, 14, QColor(C["edge"] if not kept else C["good"])
                )
                continue
            rect = QRect(x, h - 29, max(1, y - x), 25)
            q.fillRect(rect, QColor(C["goodbg"] if kept else C["cutbg"]))
            q.setPen(QColor(color))
            q.drawLine(x, h - 30, max(x, y - 1), h - 30)
            action = "− CORTAR" if kept else "+ RECUPERAR"
            full = f"{action}  {(b - a) / self.p.rate:.2f}s"
            label = next(
                (
                    t
                    for t in [full, action, action[0]]
                    if q.fontMetrics().horizontalAdvance(t) + 6 <= rect.width()
                ),
                "",
            )
            q.drawText(rect, Qt.AlignCenter, label)
            self.targets.append((rect, a, b, kept))

    def paintEvent(self, e):
        q = QPainter(self)
        q.fillRect(self.rect(), QColor(C["canvas"]))
        if not self.p:
            return
        w, h = self.width(), self.height()
        cy = h // 2
        length = self.right - self.left
        if self.cache is None or len(self.cache) != w:
            if self.data is not None:
                indices = np.arange(w, dtype=np.int64) * length // w
                peak = np.maximum.reduceat(np.abs(self.data).max(axis=1), indices)
                self.cache = np.column_stack((peak, peak))
            elif self.index is not None:
                self.cache = envelope(self.index, self.left, self.right, w)
            else:
                self.cache = np.zeros((w, 2))
        font = QFont(MONO)
        font.setPixelSize(11)
        q.setFont(font)
        interval = length / self.p.rate / max(1, w // 118)
        steps = (
            0.0005,
            0.001,
            0.002,
            0.005,
            0.01,
            0.02,
            0.05,
            0.1,
            0.2,
            0.5,
            1,
            2,
            5,
            10,
            15,
            30,
            60,
            120,
            300,
            600,
            900,
            1800,
            3600,
            7200,
            14400,
        )
        major = next((v for v in steps if v >= interval), interval)
        unit = max(1, round(major * self.p.rate / 5))
        for i in range((self.left + unit - 1) // unit, self.right // unit + 1):
            x = self.x(i * unit)
            q.setPen(QColor(C["grid"]))
            q.drawLine(x, 21 if i % 5 else 0, x, 25 if i % 5 else h - 32)
            if i % 5 == 0 and x < w - 92:
                q.setPen(QColor(C["muted"]))
                t = stamp(i * unit / self.p.rate)
                q.drawText(x + 5, 15, t[:-4] if major >= 1 else t)
        if major >= 1:
            q.setPen(QColor(C["muted"]))
            q.drawText(w - 61, 15, stamp(self.right / self.p.rate)[:-4])
        q.setPen(QColor(C["grid"]))
        q.drawLine(0, 25, w, 25)
        q.drawLine(0, cy, w, cy)
        self.draw_lane(q, w, h)
        kept = np.zeros(w, dtype=bool)
        for a, b in self.p.spans:
            if a >= self.right:
                break
            if b <= self.left:
                continue
            x, y = max(0, self.x(a)), min(w, self.x(b))
            kept[x:y] = True
            q.fillRect(x, h - 31, y - x, 2, QColor(C["shadow"]))
        if self.data is None:
            kept[:] = True
            for a, b, k in self.parts:
                x, y = max(0, self.x(a)), min(w, self.x(b))
                if y - x >= 3:
                    kept[x:y] = k
        for x, (peak, rms) in enumerate(self.cache):
            q.setPen(QColor(C["wave"] if kept[x] else C["edge"]))
            if self.data is None:
                if self.index is None:
                    break
                q.setPen(QColor(C["shadow"] if kept[x] else C["edge"]))
                outer = max(1, int(min(1, peak) * (h / 2 - 38)))
                q.drawLine(x, cy - outer, x, cy + outer)
                q.setPen(QColor(C["wave"] if kept[x] else C["cut"]))
                peak = min(peak / 2.6, rms * 1.85)
            dy = max(1, int(min(1, peak * 2.6) * (h / 2 - 38)))
            q.drawLine(x, cy - dy, x, cy + dy)
        a, b = self.selection
        x, y = max(-1, min(w + 1, self.x(a))), max(-1, min(w + 1, self.x(b)))
        q.fillRect(x, 26, y - x, h - 58, QColor("#365daedf"))
        for t, color in [
            (a, C["wave"]),
            (b, C["wave"]),
            (self.mark, C["accent"]),
            (self.cursor, C["ink"]),
        ]:
            if t is not None and self.left <= t <= self.right:
                q.setPen(QPen(QColor(color), 2))
                q.drawLine(self.x(t), 25, self.x(t), h - 32)
        if self.mark is not None and self.left <= self.mark <= self.right:
            x = self.x(self.mark)
            q.fillRect(x - 4, 25, 9, 5, QColor(C["accent"]))
        if self.match:
            for offset in self.match:
                q.fillRect(
                    self.x(self.left + offset),
                    29,
                    max(2, round(0.24 * self.p.rate * w / length)),
                    4,
                    QColor(C["ai"]),
                )
