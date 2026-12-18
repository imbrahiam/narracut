import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.audio.conform import rebuild
from narracut.audio.draft import events, load_report
from narracut.review import listen

OK = ({"nota": "inicio y fin", "eventos": []}, {"input_tokens": 32})


class ListeningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "clip.wav"
        self.rate = 48000
        samples = np.random.default_rng(42).integers(
            -3000, 3000, self.rate * 6, dtype="int16"
        )
        sf.write(self.src, samples, self.rate)
        self.sha = digest(self.src)

    def test_proxy(self):
        start = 12345
        audio = listen.proxy(self.src, start, start + 48000, self.rate)
        self.assertLess(len(audio), 12000)
        data, r = sf.read(io.BytesIO(audio))
        self.assertEqual((r, data.shape), (16000, (16000,)))
        self.assertEqual(digest(self.src), self.sha)

    def test_split_and_resume(self):
        with patch(
            "narracut.review.listen.request", side_effect=[OverflowError(), OK, OK]
        ) as mocked:
            for _ in range(2):
                listen.run(self.src, self.root, "raw", 1, None, 23)
        self.assertEqual(mocked.call_count, 3)
        path = next(self.root.rglob("report.json"))
        report = load_report(path, self.src, "raw")
        a, b = report["parts"]
        self.assertEqual(a["stop"], b["start"])
        self.assertLess(b["origin"], a["stop"])
        self.assertEqual(b["stop"], self.rate * 6)
        b["start"] += 1
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "gap"):
            load_report(path, self.src, "raw")

    def test_refused_or_incomplete(self):
        with (
            patch("narracut.review.listen.request", side_effect=PermissionError()),
            self.assertRaises(PermissionError),
        ):
            listen.run(self.src, self.root, "qa", 1, None, 23)
        self.assertEqual(list(self.root.rglob("report.json")), [])
        with (
            patch("narracut.review.listen.request", side_effect=OverflowError()),
            self.assertRaises(OverflowError),
        ):
            listen.run(self.src, self.root, "qa", 1, None, 1)
        self.assertEqual(list(self.root.rglob("report.json")), [])

    def test_partial_last_block(self):
        sf.write(self.src, np.zeros(45 * self.rate + 73), self.rate)
        with patch("narracut.review.listen.request", return_value=OK):
            listen.run(self.src, self.root, "qa", 1, None, 23)
        r = load_report(next(self.root.rglob("report.json")), self.src, "qa")
        self.assertEqual(
            [x["stop"] for x in r["parts"]],
            [23 * self.rate, 45 * self.rate, 45 * self.rate + 73],
        )

    def test_bounds(self):
        for t in (-1, float("nan"), 29):
            with self.assertRaises(ValueError):
                listen.validate({"nota": "x", "eventos": [[t, "toma", "algo"]]}, 23)
        with self.assertRaises(ValueError):
            listen.run(self.src, self.root, "qa", 1, None, 45)

    def test_budget_on_split_and_cache(self):
        with patch(
            "narracut.review.listen.request", side_effect=[OverflowError(), OK, OK]
        ) as mocked:
            with self.assertRaises(PermissionError):
                listen.run(self.src, self.root, "raw", 1, None, 23, max_requests=2)
            self.assertEqual(mocked.call_count, 2)
            listen.run(self.src, self.root, "raw", 1, None, 23, max_requests=1)
            listen.run(self.src, self.root, "raw", 1, None, 23, max_requests=0)
            self.assertEqual(mocked.call_count, 3)

    def test_context_events(self):
        p = {
            "origin": 0,
            "start": 10,
            "stop": 20,
            "rate": 10,
            "result": {
                "eventos": [[0.9, "toma", "x"], [1.0, "toma", "a"], [2, "toma", "b"]]
            },
        }
        self.assertEqual(list(events({"parts": [p]})), [(10, "toma", "a")])

    def test_reference_reorder(self):
        x = sf.read(self.src, dtype="int16")[0]
        y = np.r_[x[120000:198000], x[10000:115000]] * 2
        ref = self.root / "reference.wav"
        sf.write(ref, y, self.rate)
        out = self.root / "aligned"
        rebuild(self.src, ref, out, 20 * np.log10(2))
        result = sf.read(out / "edit.wav", dtype="int16")[0]
        self.assertEqual(len(result), len(y))
        np.testing.assert_array_equal(result[300:-300:3000] * 2, y[300:-300:3000])
        self.assertFalse((out / "review.json").exists())
        self.assertEqual(digest(self.src), self.sha)
        self.assertEqual(json.loads((out / "joins.json").read_text()), [78000])

    def test_unrelated_reference(self):
        bad = self.root / "other.wav"
        sf.write(bad, np.zeros(self.rate), self.rate)
        with self.assertRaises(ValueError):
            rebuild(self.src, bad, self.root / "no")
