import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from narracut.studio.engine import source_revision, verified_digest


class TransportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "source.wav"
        sf.write(self.path, np.zeros(48000), 48000)

    def test_cache_invalidated(self):
        with patch("narracut.digest", side_effect=["first", "changed"]) as digest:
            for _ in range(2):
                self.assertEqual(
                    verified_digest(self.path, source_revision(self.path)), "first"
                )
            self.assertEqual(digest.call_count, 1)
            sf.write(self.path, np.ones(24000), 48000)
            self.assertEqual(
                verified_digest(self.path, source_revision(self.path)), "changed"
            )

    def render(self, repeat):
        from narracut.studio.__main__ import play

        job = Mock()
        job.isInterruptionRequested.side_effect = lambda: job.value.emit.call_count >= 5
        with patch("narracut.studio.__main__.sd.OutputStream") as stream:
            stream.return_value.latency = 0.0  # positions are the frames heard: none queued here
            play(job, self.path, 48000, [(0, 500), (750, 48000)], 250, 900, repeat)
            self.assertEqual(stream.call_count, 1)
            return [c.args[0] for c in job.value.emit.call_args_list]

    def test_reports_the_frame_heard_across_a_cut(self):
        # 100 frames still queued in the device: the report trails what was written and
        # crosses the cut (500 -> 750) through the kept spans.
        from narracut.studio.__main__ import play

        job = Mock()
        job.isInterruptionRequested.return_value = False
        with patch("narracut.studio.__main__.sd.OutputStream") as stream:
            stream.return_value.latency = 100 / 48000
            play(job, self.path, 48000, [(0, 500), (750, 48000)], 250, 900, None)
        self.assertEqual([c.args[0] for c in job.value.emit.call_args_list], [400, 800])

    def test_clip_stops_at_end(self):
        self.assertEqual(self.render(None), [500, 900])

    def test_resumed_loop_returns_to_original_start(self):
        self.assertEqual(self.render(0), [500, 900, 500, 900, 500])


class ReviewActionTests(unittest.TestCase):
    def setUp(self):
        try:
            from narracut.studio.desktop import Bridge, Project, memory, triage
        except ModuleNotFoundError as exc:
            if exc.name not in ("PySide6", "sounddevice"):
                raise
            self.skipTest("requires studio extra")
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(memory, "HOME", folder / "memory"))
        self.enterContext(patch.object(triage, "ROOT", folder / "triage"))
        self.path = folder / "voice.wav"
        sf.write(self.path, np.zeros(48000), 48000)
        self.bridge = Bridge(None)
        self.project = self.bridge.p = Project(self.path)
        self.project.queue = [
            (1000, 5000, "review", "intervalo"),
            (9000, 9000, "editorial", "marca"),
        ]
        self.bridge.reviews = [None, None]

    def test_reopen_from_astra_is_undoable_and_tied_to_the_clip(self):
        b = self.bridge
        b.reviews = [{"accion": "mantener", "auto": True}, None]
        self.assertEqual(b.state()["items"][0]["status"], "auto")
        b.change(["reopen", 0])
        self.assertEqual(b.state()["items"][0]["status"], "human")
        b.change(["undo"])
        self.assertEqual(b.state()["items"][0]["status"], "auto")
        b.change(["redo"])
        self.assertEqual(b.state()["items"][0]["status"], "human")
        b.p.change(2000, 3000, False)  # the clip's audio changed: the mark no longer applies
        self.assertEqual(b.state()["items"][0]["status"], "auto")

    def test_pause_is_not_saved_and_resume_restarts(self):
        b = self.bridge
        b.meta = Path(self.enterContext(tempfile.TemporaryDirectory())) / "meta.json"
        b.auto, b.job = True, "astra"
        with patch.object(b, "start_auto") as start:
            state = json.loads(b.call(json.dumps(["hold", True])))
            self.assertTrue(state["paused"] and state["auto"])
            self.assertTrue(b.cancel.is_set())
            start.assert_not_called()
            b.job = ""
            b.call(json.dumps(["hold", False]))
            start.assert_called_once()
        self.assertFalse(b.paused)

    def test_editing_inside_an_item_keeps_it_for_review(self):
        b = self.bridge
        b.reviews = [{"accion": "cortar", "auto": False, "motivo": "reinicio", "oido": "y le"}, None]
        b.change(["cut", 2000, 3000])
        item = b.state()["items"][0]
        self.assertEqual(item["status"], "human")
        self.assertTrue(item["review"]["stale"])
        self.assertEqual(b.state()["items"][1]["status"], "human")  # no Astra listening

    def test_state_revisions_increase(self):
        first, second = self.bridge.state(), self.bridge.state()
        self.assertLess(first["revision"], second["revision"])

    def test_double_confirm_is_one_undo_step(self):
        b = self.bridge
        b.change(["confirm", 0])
        b.change(["confirm", 0])
        self.assertEqual(len(b.p.undo), 1)
        with self.assertRaises(ValueError):
            b.change(["confirm", -1])

    def test_closing_starts_no_new_batch(self):
        b = self.bridge
        b.auto, b.dirty, b.closing, b.job = True, True, True, "astra"
        b.results, b.errors, b.snapshot = {}, [], b.p
        b.stages = {"astra": {"stage": "astra", "status": "running", "pct": 0}}
        with patch.object(b, "start_auto") as start:
            b.complete()
        start.assert_not_called()
        with self.assertRaises(ValueError):
            b.background("astra", lambda job: None)

    def test_discard_and_review_are_one_undo_step(self):
        b = self.bridge
        b.change(["discardReview", 0])
        self.assertEqual(b.p.spans, [(0, 1000), (5000, 48000)])
        self.assertEqual(b.p.checked, {"0": [1000, 5000, "Cortar"]})
        self.assertEqual(b.state()["items"][0]["status"], "done")
        b.change(["undo"])
        self.assertEqual(b.p.spans, b.p.base)
        self.assertFalse(b.p.checked)
        b.change(["redo"])
        self.assertEqual(b.p.checked["0"][2], "Cortar")
        self.assertEqual(b.p.spans, [(0, 1000), (5000, 48000)])

    def test_suggested_cut_removes_only_the_named_fragments(self):
        b = self.bridge
        verdict = {"accion": "cortar", "certeza": "alta", "duda": False, "auto": False,
                   "motivo": "reinicio", "oido": "y le", "precisos": [[1500, 2000], [3000, 3500]]}
        b.reviews = [verdict, None]
        self.assertEqual(b.state()["items"][0]["suggested"], [(1500, 2000), (3000, 3500)])
        with self.assertRaises(ValueError):
            b.change(["cutSuggested", 1])
        b.change(["cutSuggested", 0])
        self.assertEqual(b.p.spans, [(0, 1500), (2000, 3000), (3500, 48000)])
        self.assertEqual(b.p.checked, {"0": [1500, 3500, "Cortar"]})
        b.change(["undo"])
        self.assertEqual((b.p.spans, b.p.checked), (b.p.base, {}))

    def test_astra_applies_a_certain_cut_once_and_listens_again(self):
        b = self.bridge
        b.auto = True
        verdict = {"accion": "cortar", "certeza": "alta", "duda": False, "auto": False,
                   "motivo": "reinicio", "oido": "y le", "precisos": [[1500, 2000]]}
        b.reviews = [verdict, None]
        self.assertTrue(b.apply_suggestions())
        self.assertEqual(b.p.spans, [(0, 1500), (2000, 48000)])
        self.assertEqual(b.p.astra, {"0": [(1500, 2000)]})
        self.assertFalse(b.p.checked)
        item = b.state()["items"][0]
        self.assertEqual((item["status"], item["applied"]), ("pending", [(1500, 2000)]))
        b.reviews = [{**verdict, "precisos": [[2500, 3000]]}, None]
        self.assertFalse(b.apply_suggestions())  # a second request goes to a person
        b.reviews = [None, {**verdict, "certeza": "media", "precisos": [[8000, 8500]]}]
        self.assertFalse(b.apply_suggestions())

    def test_no_implicit_cut_at_point_or_invalid_review(self):
        for i in (1, -1, 2, False):
            with self.assertRaises(ValueError):
                self.bridge.change(["discardReview", i])
        self.assertFalse(self.project.undo)
        self.assertEqual(self.project.spans, self.project.base)

    def test_drag_extension_is_one_cut_and_one_learned_delta(self):
        import json

        from narracut.studio.desktop import memory

        b = self.bridge
        p = self.project
        p.base = p.spans = [(0, 1000), (5000, p.total)]
        b.change(["cut", 5000, 6200])
        self.assertEqual(b.state()["parts"], [(1000, 6200, False)])
        path = memory.HOME / (p.key + ".json")
        example = next(iter(json.loads(path.read_text()).values()))
        self.assertEqual(example[:2], [5000, 6200])
        self.assertIn("derecha, 25.0 ms", example[2])
        b.change(["undo"])
        self.assertEqual(p.spans, p.base)
        self.assertFalse(json.loads(path.read_text()))
        b.change(["redo"])
        self.assertEqual(b.state()["parts"], [(1000, 6200, False)])
        b.change(["restore", 1000, 6200])
        self.assertEqual(p.spans, [(0, p.total)])

    def test_restore_and_confirm_undo_together(self):
        b = self.bridge
        b.p.base = b.p.spans = [(0, 1000), (5000, b.p.total)]
        b.change(["restoreReview", 0])
        self.assertEqual(b.p.checked["0"][2], "Conservar")
        self.assertEqual(b.p.spans, [(0, b.p.total)])
        b.change(["undo"])
        self.assertEqual(b.p.spans, b.p.base)
        self.assertFalse(b.p.checked)

    def test_remote_review_is_not_reloaded_for_local_cut(self):
        b = self.bridge
        b.p.rate = 1000
        with patch("narracut.studio.desktop.triage.cached", return_value=None) as fetch:
            b.change(["cut", 1000, 2000])
            fetch.assert_called_once_with(b.p, 0)

    def test_appearance_defaults_to_system_and_persists_only_valid_modes(self):
        from PySide6.QtCore import QSettings

        from narracut.studio.desktop import Bridge

        settings = str(self.path.parent / "theme.ini")
        for current, choice in [
            ("system", "light"),
            ("light", "dark"),
            ("dark", "invalid"),
            ("dark", "system"),
            ("system", "system"),
        ]:
            bridge = Bridge(None)
            bridge.preferences = QSettings(settings, QSettings.IniFormat)
            self.assertEqual(bridge.initialTheme, current)
            bridge.saveTheme(choice)
