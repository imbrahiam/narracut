import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from narracut import init
from narracut.asr import literal
from narracut.asr.bench_es import score
from narracut.asr.check_gaps import compare, regions
from narracut.asr.context import read_index
from narracut.review.preflight import group


class LiteralTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "raw.wav"
        self.rate = 48000
        self.net = Mock()
        self.net.generate.return_value = SimpleNamespace(
            text="Así mañana.",
            segments=[
                {
                    "words": [
                        {"word": "Así", "start": 0.1, "end": 0.35},
                        {"word": "mañana.", "start": 0.4, "end": 0.85},
                    ]
                }
            ],
            unaligned_words=None,
            alignment_error=None,
        )

    def test_boundaries_and_stereo(self):
        x = np.linspace(0, 1, 24 * self.rate + 1)
        x[20 * self.rate : 21 * self.rate] = 0
        sf.write(self.source, np.column_stack((x, -x)), self.rate)
        with sf.SoundFile(self.source) as f:
            spans = list(literal.windows(f))
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[0][1], spans[1][0])
            self.assertTrue(20 * self.rate < spans[0][1] < 21 * self.rate)
            self.assertEqual(spans[1][1], len(x))
            y = literal.audio16(f, 0, self.rate)
            self.assertEqual(len(y), 16000)
            self.assertGreater(np.std(y), 0.001)

    def test_absolute_times_and_fallback(self):
        sf.write(self.source, np.zeros(4 * self.rate), self.rate)
        with sf.SoundFile(self.source) as f:
            self.net.generate.return_value.segments[0]["words"][1]["end"] = 0.4
            p = literal.transcribe_part(self.net, f, self.rate, f.frames)
            self.assertEqual(p["words"][0]["start"], 52800)
            self.assertEqual(len(p["unaligned"]), 1)
            c = list(literal.subtitles(p, self.rate))
            self.assertEqual(c[0]["text"], "Así mañana.")
            self.assertTrue(c[0]["approximate"])
            self.assertEqual(
                literal.stamp(3661 * self.rate + 24000, self.rate), "01:01:01,500"
            )

    def test_resume_and_index_without_review(self):
        sf.write(self.source, np.zeros(48 * self.rate), self.rate)
        job = self.root / "job"
        init(self.source, job)
        original = (job / "review.json").read_bytes()
        model = self.root / "model"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"test")
        with (
            patch("importlib.metadata.version", return_value="test"),
            patch("narracut.asr.literal.load_model", return_value=self.net) as loader,
        ):
            for _ in range(2):
                dest = literal.run(self.source, model, self.root / "out", job=job)
            loader.assert_called_once()
        self.assertEqual(original, (job / "review.json").read_bytes())
        _, files, rows = read_index(job, dest / "settings.json")
        self.assertEqual(len(files), 2)
        self.assertEqual(rows[0]["timed"][0], ["Así", 0.1])
        self.assertIn(
            "00:00:00,100 --> 00:00:00,850", (dest / "transcript.srt").read_text()
        )
        self.assertIn("4800,16800,Así", (dest / "words.csv").read_text(encoding="utf-8"))
        self.assertEqual(json.loads((dest / "warnings.json").read_text()), [])

    def test_active_gaps(self):
        x = np.zeros(6 * self.rate)
        x[self.rate : 2 * self.rate] = 0.03
        x[2 * self.rate : 3 * self.rate] = 0.05
        sf.write(self.source, x, self.rate)
        tokens = [
            {"start": 0, "end": self.rate},
            {"start": 2 * self.rate, "end": int(2.25 * self.rate)},
            {"start": 3 * self.rate, "end": 4 * self.rate},
        ]
        with sf.SoundFile(self.source) as f:
            self.assertEqual(
                list(regions(f, [{"start": 0, "end": len(x), "words": tokens}])),
                [(self.rate, 3 * self.rate)],
            )

    def test_repeat_timestamps(self):
        tokens = [
            ["Así", 0],
            ["mañana", 0.1],
            ["volverán", 0.4],
            ["así", 1.31],
            ["mañana", 1.5],
            ["volverán", 1.9],
        ]
        rows = [
            {
                "block": 0,
                "start": 0,
                "end": 10,
                "text": " ".join(w for w, _ in tokens),
                "timed": tokens,
            }
        ]
        self.assertEqual(group(rows)[0]["second_s"], 1.31)

    def test_literal_repetitions(self):
        result = score("así mañana así mañana", "¡Así, mañana!", "así mañana", 2)
        self.assertEqual(result["errors"], 2)
        self.assertFalse(result["matched"])

    def test_comparison_keeps_distinct_readings(self):
        a, b, c = [self.root / n for n in ("nano.json", "full.json", "report.csv")]
        row = {
            "file": "12-34.json",
            "time": "00:00:01,000",
            "gap_start_s": 1,
            "gap_end_s": 2,
            "original": "hoy",
            "retry": "hoy hoy",
        }
        a.write_text(json.dumps({"settings": {}, "checks": [dict(row, short="ayer")]}))
        b.write_text(
            json.dumps({"settings": {}, "checks": [dict(row, retry="mañana")]})
        )
        compare(a, b, c)
        self.assertIn("hoy,hoy hoy,mañana,ayer", c.read_text(encoding="utf-8-sig"))
        b.write_text(
            json.dumps({"settings": {"source_sha256": "other"}, "checks": [row]})
        )
        with self.assertRaises(ValueError):
            compare(a, b, c)
