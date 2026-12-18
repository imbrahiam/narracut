import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut.audio.master import process
from narracut.review.preflight import group, pauses


class VoiceTests(unittest.TestCase):
    def test_same_boundary(self):
        phrase = {"start": 44, "end": 46, "text": "la misma toma en ambos bloques"}
        self.assertEqual(group([{**phrase, "block": 0}, {**phrase, "block": 1}]), [])

    def test_restart(self):
        r = group(
            [
                {
                    "start": 20,
                    "end": 27,
                    "block": 0,
                    "text": "Así mañana volverán así mañana volverán con energía",
                }
            ]
        )
        self.assertEqual(len(r), 1)

    def test_stereo(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.wav"
            x = np.zeros((48000, 2))
            x[24000:, 1] = 0.4
            sf.write(p, x, 48000)
            self.assertEqual(pauses(p), [[0, 0.5]])

    def test_master(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.wav"
            dest = p.with_name("voice.wav")
            t = np.arange(144000) / 48000
            sf.write(p, 0.08 * np.sin(2 * np.pi * 440 * t), 48000)
            report = process(p, dest)
            self.assertEqual(report["frames"], len(t))
            self.assertLessEqual(report["after"]["tp"], -2)
            self.assertAlmostEqual(report["after"]["i"], -18, delta=0.2)
            self.assertEqual(sf.info(dest).subtype, "PCM_24")
            with self.assertRaises(ValueError):
                process(p, dest)
