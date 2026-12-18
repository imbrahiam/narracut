import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from narracut.studio import controls, memory, overview
    from narracut.studio.__main__ import Studio
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "sounddevice"):
        raise
    Studio = None


@unittest.skipIf(Studio is None, "requires studio extra")
class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        controls.style(self.app)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(memory, "HOME", tmp / "learning"))
        self.enterContext(patch.object(overview, "CACHE", tmp / "peak"))
        source = tmp / "review.wav"
        sf.write(source, np.zeros(48000), 48000)
        w = self.w = Studio()
        self.addCleanup(w.close)
        w.show()
        w.load(source)
        w.results = [
            (12000, 13500, "editorial", "primero"),
            (24000, 26000, "review", "segundo"),
        ]
        w.analyzed()
        self.app.processEvents()

    def test_auto_and_filter(self):
        self.assertFalse(controls.resolve("auto", Qt.ColorScheme.Light))
        self.assertTrue(controls.resolve("auto", Qt.ColorScheme.Dark))
        w = self.w
        w.search.setText("segundo")
        w.set_theme("dark", False)
        before = controls.C["ink"]
        w.set_theme("light", False)
        self.assertNotEqual(before, controls.C["ink"])
        self.assertEqual(w.search.text(), "segundo")
        w.search.setFocus()
        QTest.keyClick(w.search, Qt.Key_Return)
        self.assertEqual(w.idx, 1)
        self.assertFalse(w.p.checked)
        w.set_filter(2)
        self.assertFalse(w.done.isEnabled())
        self.assertTrue(w.empty.isVisible())

    def test_pin_and_reopen(self):
        w = self.w
        w.confirm()
        self.assertEqual(w.idx, 1)
        w.seek.repaint()
        QTest.mouseClick(w.seek, Qt.LeftButton, pos=QPoint(w.seek.width() // 4, 5))
        self.assertEqual(w.idx, 0)
        self.assertIn("Reabrir", w.done.text())
        w.done.click()
        self.assertEqual(w.meter.value(), 0)
        self.assertEqual(w.p.spans, w.p.base)
        w.history(True)
        self.assertEqual(w.meter.value(), 1)
        w.tabs[3].click()
        self.assertTrue(w.items.item(1).isHidden())
