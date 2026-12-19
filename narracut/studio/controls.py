"""Application colours, icon buttons and the review list delegate."""

import sys
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRect, QSettings, QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QPushButton, QStyle, QStyledItemDelegate

MONO = "Menlo" if sys.platform == "darwin" else "Consolas"
MODES = {
    "auto": ("monitor", "Sistema"),
    "dark": ("moon", "Oscuro"),
    "light": ("sun", "Claro"),
}
# Semantic pairs, dark first. The waveform, timeline and queue use the same tokens.
PAIRS = {
    "bg": ("#101115", "#eef0f3"),
    "panel": ("#191b21", "#fafbfc"),
    "field": ("#22252d", "#e8ecf1"),
    "line": ("#30333c", "#d4dae1"),
    "ink": ("#f1f2f5", "#151b25"),
    "muted": ("#a2abba", "#556172"),
    "low": ("#717987", "#7a8492"),
    "hover": ("#2c303a", "#dee4ec"),
    "accent": ("#ff655f", "#be302e"),
    "solid": ("#ec504c", "#c73131"),
    "hot": ("#ff625d", "#aa2728"),
    "tint": ("#382327", "#fce7e5"),
    "wave": ("#8bcbec", "#186b98"),
    "shadow": ("#3c6b86", "#93bcd4"),
    "canvas": ("#12171e", "#f8fbfd"),
    "grid": ("#25303b", "#dfe7ee"),
    "select": ("#20384a", "#d4eaf7"),
    "sky": ("#a6d9fa", "#125d84"),
    "cut": ("#ffb579", "#924404"),
    "cutbg": ("#432f24", "#ffe5cf"),
    "gap": ("#302621", "#f8eee5"),
    "edge": ("#ad724b", "#ba7c4d"),
    "good": ("#86daba", "#116546"),
    "goodbg": ("#1a3832", "#d4efe3"),
    "ai": ("#c0b6ec", "#574681"),
    "aibg": ("#272432", "#eae6f4"),
    "white": ("#ffffff", "#ffffff"),
}
C = {key: value[0] for key, value in PAIRS.items()}


def setting():
    return QSettings("NarraCut", "Studio")


def resolve(mode, scheme):
    return mode == "dark" or (mode == "auto" and scheme != Qt.ColorScheme.Light)


@lru_cache
def icon(name, color):
    svg = (
        (Path(__file__).parent / "icons" / (name + ".svg"))
        .read_text(encoding="utf-8")
        .replace("currentColor", color)
    )
    image = QPixmap(72, 72)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(image)


def repaint_button(btn):
    name = btn.property("glyph")
    if name:
        token = {
            "primary": "white",
            "ai": "ai",
            "cut": "cut",
            "restore": "good",
            "brand": "accent",
            "confirm": "ink",
        }.get(btn.objectName(), "muted")
        btn.setIcon(icon(name, C[token]))


def glyph(btn, name):
    btn.setProperty("glyph", name)
    repaint_button(btn)


def tool(layout, name, title, fn, text="", tone="", size=18):
    button = QPushButton(text)
    button.setObjectName(tone)
    button.setCursor(Qt.PointingHandCursor)
    button.setFocusPolicy(Qt.NoFocus)
    glyph(button, name)
    button.setIconSize(QSize(size, size))
    button.setToolTip(title)
    button.setAccessibleName(title)
    button.clicked.connect(lambda: fn())
    layout.addWidget(button)
    return button


class ReviewRow(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(100, 67)

    def paint(self, q, opt, index):
        row = index.data(Qt.UserRole)
        if not row:
            return
        time, reason, phrase, priority, done = row
        q.save()
        r = opt.rect
        active = bool(opt.state & QStyle.State_Selected)
        hover = bool(opt.state & QStyle.State_MouseOver)
        if active or hover:
            q.fillRect(r, QColor(C["field" if active else "hover"]))
        if active:
            q.fillRect(r.left(), r.top() + 5, 3, r.height() - 10, QColor(C["accent"]))
        if not active:
            q.fillRect(r.left() + 13, r.bottom(), r.width() - 26, 1, QColor(C["line"]))
        tone = "good" if done else "accent" if priority else "muted"
        name = "circle-check" if done else "flag" if priority else "audio-lines"
        icon(name, C[tone]).paint(q, QRect(r.left() + 14, r.top() + 13, 14, 14))
        font = QFont(MONO)
        font.setPixelSize(11)
        q.setFont(font)
        q.setPen(QColor(C["muted"]))
        q.drawText(r.adjusted(0, 9, -14, -36), Qt.AlignRight | Qt.AlignVCenter, time)
        font = QFont(QApplication.font())
        font.setPixelSize(13)
        font.setWeight(QFont.DemiBold)
        q.setFont(font)
        q.setPen(QColor(C["ink" if active or not priority else tone]))
        q.drawText(
            r.left() + 36,
            r.top() + 25,
            q.fontMetrics().elidedText(reason, Qt.ElideRight, r.width() - 117),
        )
        font.setWeight(QFont.Normal)
        q.setFont(font)
        q.setPen(QColor(C["ink" if active else "muted"]))
        q.drawText(
            r.left() + 14,
            r.top() + 49,
            q.fontMetrics().elidedText(phrase, Qt.ElideRight, r.width() - 28),
        )
        q.restore()


def apply_theme(app, mode):
    dark = resolve(mode, app.styleHints().colorScheme())
    C.update({key: pair[0 if dark else 1] for key, pair in PAIRS.items()})
    sheet = """
    QWidget {background:@bg;color:@ink;font-size:14px;selection-background-color:@select;selection-color:@ink}
    QLabel {background:transparent}
    QLabel#subtle {color:@muted;font-size:12px}
    QLabel#kind {color:@accent;font:600 12px @mono;letter-spacing:1px}
    QLabel#clock {font:600 19px @mono;color:@ink}
    QLabel#status {color:@muted;font:12px @mono}
    QLabel#advice {color:@ai;font-size:14px;padding:4px 0 4px 12px;border-left:2px solid @ai}
    QLabel#brand {font:700 14px @mono;letter-spacing:2px}
    QLabel#count {font:12px @mono;color:@muted}
    QLabel#divider {background:@line}
    QToolTip {background:@panel;color:@ink;padding:6px;border:1px solid @line}
    QWidget#strip,QWidget#rail {background:@panel;border:1px solid @line;border-radius:8px}
    QPushButton {background:transparent;border:0;padding:8px;border-radius:5px;color:@muted}
    QPushButton:hover {background:@hover;color:@ink}
    QPushButton:checked {color:@ink;background:@field}
    QPushButton#mode {font-size:12px;padding:7px 10px}
    QPushButton#mode:checked {background:@hover;color:@ink;font-weight:600}
    QPushButton#primary {background:@solid;color:@white;padding:11px 20px;border-radius:7px}
    QPushButton#primary:hover {background:@hot}
    QPushButton#ai {background:@aibg;color:@ai;padding:9px 13px;font-size:13px;font-weight:600}
    QPushButton#ai:hover {border:1px solid @ai;padding:8px 12px}
    QPushButton#outline,QPushButton#confirm {border:1px solid @line;color:@ink;padding:9px 14px;font-weight:600;font-size:13px}
    QPushButton#confirm {background:@field}
    QPushButton#confirm:hover {background:@hover}
    QPushButton#cut,QPushButton#restore {font-size:13px;font-weight:600;padding:9px 12px}
    QPushButton#cut:enabled {background:@cutbg;color:@cut}
    QPushButton#restore:enabled {background:@goodbg;color:@good}
    QPushButton#cut:hover:enabled {border:1px solid @cut;padding:8px 11px}
    QPushButton#restore:hover:enabled {border:1px solid @good;padding:8px 11px}
    QPushButton:disabled,QPushButton#ai:disabled,QPushButton#confirm:disabled {color:@low;background:transparent}
    QListWidget {background:transparent;border:0;outline:0}
    QLineEdit,QSpinBox {padding:8px;background:@field;border:1px solid transparent;border-radius:5px;placeholder-text-color:@muted;font-size:13px}
    QLineEdit:focus,QSpinBox:focus {border:1px solid @shadow}
    QProgressBar {max-height:4px;border:0;background:@line}
    QProgressBar::chunk {background:@accent}
    QProgressBar#meter {max-height:3px}
    QProgressBar#meter::chunk {background:@good}
    QScrollBar:vertical {background:transparent;width:5px}
    QScrollBar::handle:vertical {background:@line;min-height:27px;border-radius:2px}
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
    QMenu {background:@panel;padding:5px;border:1px solid @line}
    QMenu::item {padding:8px 24px;border-radius:4px}
    QMenu::item:selected {background:@hover}
    """
    values = {**C, "mono": MONO}
    for token in sorted(values, key=len, reverse=True):
        sheet = sheet.replace("@" + token, values[token])
    app.setStyleSheet(sheet)
    for widget in app.allWidgets():
        if isinstance(widget, QPushButton):
            repaint_button(widget)
        widget.update()


def style(app):
    app.setStyle("Fusion")
    apply_theme(app, setting().value("theme", "auto"))
