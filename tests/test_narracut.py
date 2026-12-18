import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import narracut as nc


class TestEdit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name) / "job"
        self.src = self.job.parent / "src.wav"
        sf.write(self.src, np.repeat([0.25, -0.25], 24000), 48000)
        nc.init(self.src, self.job)
        self.state = json.loads((self.job / "review.json").read_text())
        self.chunk = self.state["chunks"][0]
        self.chunk.update(reviewed=True, notes="test")

    def test_unresolved(self):
        self.chunk["unresolved"] = ["Two plausible takes"]
        with self.assertRaises(ValueError):
            nc.render(self.job, self.state)

    def test_review(self):
        self.chunk["reviewed"] = False
        with self.assertRaises(ValueError):
            nc.render(self.job, self.state)

    def test_reorder(self):
        self.state["sequence"] = [[24000, 48000, "B"], [0, 24000, "A"]]
        nc.render(self.job, self.state)
        x, r = sf.read(self.job / "edit.wav")
        self.assertEqual((r, len(x), x[500], x[-500]), (48000, 48000, -0.25, 0.25))
        self.assertEqual(json.loads((self.job / "joins.json").read_text()), [24000])

    def test_cut(self):
        self.chunk["cuts"] = [[18000, 30000, "retry"]]
        nc.render(self.job, self.state)
        self.assertEqual(sf.info(self.job / "edit.wav").frames, 36000)
        with self.assertRaisesRegex(OSError, "File exists"):
            nc.render(self.job, self.state)

    def test_overlap(self):
        self.chunk["cuts"] = [[100, 200, "a"], [150, 300, "b"]]
        with self.assertRaises(ValueError):
            nc.render(self.job, self.state)

    def test_changed_source(self):
        self.src.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            nc.render(self.job, self.state)
