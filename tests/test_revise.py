import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree.ElementTree import Element, SubElement

import numpy as np
import soundfile as sf

from narracut.audio.audacity import extract
from narracut.audio.revise import subtract
from narracut.review import listen
from narracut.review.packets import prepare
from narracut.review.resume_qa import missing, remap


class RevisionTests(unittest.TestCase):
    def test_cross_join(self):
        spans = [(5, 10), (15, 21), (22, 24)]
        self.assertEqual(
            subtract(spans, [[2, 8, "take"]]), [(5, 7), (18, 21), (22, 24)]
        )
        for cuts in [
            [[2, 4, "a"], [3, 7, "b"]],
            [[0, 13, "all"]],
            [[2, 14, "overrun"]],
        ]:
            with self.assertRaises(ValueError):
                subtract(spans, cuts)

    def test_mapping(self):
        cuts = [[1, 3, "a"], [10, 15, "b"]]
        self.assertEqual(remap(3, 10, cuts), 2)
        self.assertEqual(remap(15, 17, cuts), 7)
        self.assertIsNone(remap(9, 11, cuts))
        self.assertEqual(
            list(missing([{"start": 2, "stop": 10}], 38, 1)),
            [(0, 2), (10, 33), (33, 38)],
        )

    def test_restore_and_replace(self):
        spans = [(10, 20), (25, 35)]
        cuts = [[10, 10, "restore", [20, 23]], [13, 15, "retake", [28, 29]]]
        self.assertEqual(subtract(spans, cuts), [(10, 23), (25, 29), (30, 35)])
        self.assertEqual(remap(0, 10, cuts), 0)
        self.assertEqual(remap(10, 12, cuts), -3)
        self.assertIsNone(remap(9, 11, cuts))
        self.assertEqual(remap(15, 20, cuts), -2)
        for bad in [
            [10, 10, "reuse", [19, 23]],
            [10, 10, "overlap", [22, 26]],
            [10, 10, "empty"],
            [10, 11, "backward", [24, 23]],
        ]:
            with self.assertRaises(ValueError):
                subtract(spans, [bad])

    def test_local_review_coverage(self):
        from types import SimpleNamespace

        from narracut.review.local_qa import windows

        info = SimpleNamespace(frames=49000, samplerate=1000)
        manifest = {
            "mode": "qa",
            "sha256": "abc",
            "frames": 49000,
            "rate": 1000,
            "parts": [{"start": 0, "stop": 20000}],
            "pending": [[20000, 43000], [43000, 49000]],
            "covered_frames": 20000,
        }
        self.assertEqual(
            windows(manifest, info, "abc"), [(20000, 43000), (43000, 49000)]
        )
        with self.assertRaises(ValueError):
            windows(manifest, info, "xyz")
        with self.assertRaises(ValueError):
            windows({**manifest, "pending": []}, info, "abc")

    def test_billing(self):
        with patch("narracut.review.listen.subprocess.run") as run:
            run.return_value.returncode = 1
            run.return_value.stderr = b"HTTP 429 billing_not_active None"
            with self.assertRaises(PermissionError):
                listen.request("test", b"")
            run.assert_called_once()

    def test_packets(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src = d / "audio.wav"
            sf.write(src, np.sin(np.arange(48000 * 3) * 0.2) * 0.3, 48000)
            report = prepare(src, d, 1)
            self.assertEqual(len(report["parts"]), 3)
            with patch("narracut.review.packets.proxy") as encoder:
                self.assertEqual(prepare(src, d, 1), report)
                encoder.assert_not_called()

    def test_aup4(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src = d / "test.aup4"
            db = sqlite3.connect(src)
            db.execute("create table autosave(id integer)")
            db.execute(
                "create table sampleblocks(blockid integer,sampleformat integer,samples blob)"
            )
            root = Element("project", {"rate": 48000, "audacityversion": "4.0.1"})
            for k in [0, 1]:
                track = SubElement(
                    root,
                    "wavetrack",
                    {
                        "channel": k,
                        "linked": 3 if k == 0 else 0,
                        "rate": 48000,
                        "pan": 0,
                        "gain": 1,
                        "mute": False,
                    },
                )
                clip = SubElement(
                    track,
                    "waveclip",
                    {
                        "name": "test",
                        "offset": 2 / 48000,
                        "trimLeft": 1 / 48000,
                        "trimRight": 1 / 48000,
                        "centShift": 0,
                        "clipStretchRatio": 1,
                    },
                )
                seq = SubElement(clip, "sequence", {"numsamples": 5})
                SubElement(
                    seq, "waveblock", {"start": 0, "length": 5, "blockid": k + 1}
                )
                x = np.array([0, 2, 0.25, 0.5, 0], dtype="<f4") * (-1 if k else 1)
                db.execute(
                    "insert into sampleblocks values(?,?,?)",
                    (k + 1, 262159, x.tobytes()),
                )
            db.commit()
            db.close()
            out = d / "extract"
            with patch("narracut.audio.audacity.project", return_value=root):
                extract(src, out)
            x = sf.read(out / "original.wav")[0]
            self.assertEqual(x.shape, (6, 2))
            np.testing.assert_equal(x[:3], 0)
            np.testing.assert_equal(x[3], [2, -2])
            self.assertLess(np.abs(sf.read(out / "input.wav")[0]).max(), 1)
            self.assertEqual(
                json.loads((out / "project.json").read_text())["input_gain"], 0.475
            )
