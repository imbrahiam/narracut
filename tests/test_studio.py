import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.studio.acoustic import repetition
from narracut.studio.engine import Project, blocks, duration, export, modify


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "in.wav"
        self.data = np.random.default_rng(42).normal(0, 0.1, (48000, 2))
        sf.write(self.path, self.data, 48000)
        self.p = Project(self.path)

    def test_merge(self):
        self.assertEqual(modify([(1, 4), (7, 9)], 3, 8, True), [(1, 9)])
        self.assertEqual(modify([(1, 4), (7, 9)], 3, 8, False), [(1, 3), (8, 9)])
        with self.assertRaises(ValueError):
            self.p.change(2, 2, False)

    def test_history(self):
        self.p.change(1, 500, False)
        self.assertEqual(Project(self.path).spans, [(0, 1), (500, 48000)])
        self.p.history(True)
        self.assertEqual(self.p.spans, self.p.base)
        self.p.history(False)
        self.p.change(1, 500, True)
        self.assertEqual(Project(self.path).spans, self.p.base)

    def test_alerts(self):
        draft = self.root / "draft"
        draft.mkdir()
        raw = {
            "source": str(self.path),
            "source_sha256": digest(self.path),
            "frames": 40000,
        }
        (draft / "raw.json").write_text(json.dumps(raw))
        (draft / "plan.json").write_text(
            json.dumps(dict(raw, spans=[(0, 20000), (28000, 48000)]))
        )
        (self.root / "estado.json").write_text(
            json.dumps({"editorial_review": [{"seconds": 0.5, "note": "test"}]})
        )
        p = Project(self.root)
        self.assertEqual(p.queue[0][:2], (32000, 32000))
        p.change(32000, 32000, index=0)
        self.assertIn("0", Project(self.root).checked)
        p.change(30000, 33000, False)
        self.assertFalse(p.checked)

    def test_pending_items_can_be_intervals(self):
        draft = self.root / "spots" / "draft"
        draft.mkdir(parents=True)
        raw = {"source": str(self.path), "source_sha256": digest(self.path), "frames": 48000}
        (draft / "raw.json").write_text(json.dumps(raw))
        (draft / "plan.json").write_text(json.dumps(dict(raw, spans=[(0, 48000)])))
        (self.root / "spots" / "pendientes.csv").write_text(
            "unidad,riesgo,inicio_original_s,fin_original_s,posicion_montaje_s,texto,decision\n"
            "7,duda,0.25,0.5,,hola,\n3,punto,0.75,,,adiós,\n", encoding="utf-8"
        )
        q = Project(self.root / "spots").queue
        self.assertEqual([x[:2] for x in q], [(12000, 24000), (36000, 36000)])

    def test_relinked_raw_is_remembered(self):
        import shutil

        draft = self.root / "obra" / "draft"
        draft.mkdir(parents=True)
        moved = self.root / "lejos.wav"
        raw = {"source": str(self.root / "perdido.wav"), "source_sha256": digest(self.path), "frames": 48000}
        (draft / "raw.json").write_text(json.dumps(raw))
        (draft / "plan.json").write_text(json.dumps(dict(raw, spans=[(0, 48000)])))
        shutil.copy(self.path, moved)
        with self.assertRaises(ValueError):
            Project(self.root / "obra", relink=lambda: "")  # cancelled dialog
        p = Project(self.root / "obra", relink=lambda: str(moved))
        self.assertTrue(p.relinked)
        p.commit(p.spans, p.checked)
        again = Project(self.root / "obra", relink=lambda: self.fail("asked twice"))
        self.assertEqual(again.source, moved)

    def test_touching_spans_play_without_a_fade(self):
        sf.write(self.root / "uno.wav", np.full(4800, 0.5), 48000)
        whole = np.concatenate([x for _, x in blocks(self.root / "uno.wav", [(0, 4800)], 0, 4800)])
        split = np.concatenate(
            [x for _, x in blocks(self.root / "uno.wav", [(0, 2400), (2400, 4800)], 0, 4800)]
        )
        np.testing.assert_array_equal(whole, split)

    def test_shared_render(self):
        spans = [(20, 80), (300, 12100), (13000, 48000)]

        def render(a, b, n):
            return np.concatenate([x for _, x in blocks(self.path, spans, a, b, n)])

        ref = render(0, 48000, 8000)
        np.testing.assert_array_equal(render(0, 48000, 17), ref)
        np.testing.assert_array_equal(
            render(31, 13002, 17), ref[11 : duration(spans, 13002)]
        )
        for ext in ("wav", "flac"):
            path = self.root / f"out.{ext}"
            export(self.path, spans, 0, 48000, path)
            self.assertEqual(sf.info(path).subtype, "PCM_24")
            np.testing.assert_allclose(sf.read(path)[0], ref, atol=2**-22)
            original = digest(path)
            with self.assertRaises(OSError):
                export(self.path, spans, 0, 48000, path)
            self.assertEqual(digest(path), original)

    def test_acoustic(self):
        self.assertIsNone(repetition(np.zeros_like(self.data), 48000))
        a, b = repetition(np.tile(self.data, (2, 1)), 48000)
        self.assertEqual(b - a, 48000)

    def test_scan(self):
        from narracut.studio.acoustic import scan

        sf.write(self.path, np.tile(self.data, (2, 1)), 48000)
        p = Project(self.path)
        p.queue = scan(self.path, lambda progress: None, lambda: False)
        self.assertEqual(len(p.queue), 1)
        p.change(*p.queue[0][:2], index=0)
        saved = Project(self.path)
        self.assertEqual(saved.queue[0][0], p.queue[0][0])
        self.assertEqual(saved.spans, p.base)
        self.assertIn("0", saved.checked)

    def test_gap_boundaries_and_restore(self):
        from narracut.studio.engine import fragments

        p = self.p
        p.spans = p.base = [(10, 150), (151, 47000)]
        self.assertEqual(
            list(fragments(p)),
            [(0, 10, False), (150, 151, False), (47000, 48000, False)],
        )
        p.change(150, 151, True)
        self.assertIn((150, 151, True), list(fragments(p)))
        p.change(150, 151, False)
        self.assertEqual(p.spans, p.base)
        p.change(100, 150, False)
        self.assertIn((100, 150, False), list(fragments(p)))
        p.change(100, 150, True)
        self.assertEqual(p.spans, p.base)

    def test_breath_preserves_time_and_matches_playback(self):
        p = self.p
        p.breath(5400, 16400)
        restored = Project(self.path)
        self.assertEqual(restored.breaths, [(5400, 16400)])
        self.assertEqual(restored.spans, p.base)
        data = sf.read(self.path, dtype="float32")[0]
        rendered = np.concatenate(
            [x for _, x in blocks(p.source, p.spans, 0, p.total, 1024, p.breaths)]
        )
        np.testing.assert_array_equal(rendered[:5401], data[:5401])
        np.testing.assert_array_equal(rendered[16399:], data[16399:])
        np.testing.assert_allclose(
            rendered[6200:15000], data[6200:15000] * 10 ** (-24 / 20), atol=1e-7
        )
        dest = self.root / "soft.wav"
        export(p.source, p.spans, 0, p.total, dest, breaths=p.breaths)
        np.testing.assert_allclose(sf.read(dest)[0], rendered, atol=2e-7)
        p.history(True)
        self.assertFalse(p.breaths)
        p.history(False)
        p.breath(5400, 16400, False)
        self.assertFalse(p.breaths)

    def test_breath_cannot_cross_a_cut(self):
        self.p.change(3000, 4500, False)
        with self.assertRaises(ValueError):
            self.p.breath(2000, 5000)
