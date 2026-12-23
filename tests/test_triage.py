import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut.studio import triage
from narracut.studio.engine import Project

CLEAR = {
    "accion": "mantener",
    "duda": False,
    "motivo": "La toma conserva el inicio.",
    "oido": "hola",
    "certeza": "alta",
}


class TriageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(triage, "ROOT", self.root / "reviews"))
        self.enterContext(patch.object(triage.memory, "HOME", self.root / "learning"))
        self.path = self.root / "source.wav"
        sf.write(self.path, np.zeros(16000 * 18), 16000)
        self.p = Project(self.path)
        self.p.queue = [
            (48000, 48000, "review", "prueba"),
            (230000, 230010, "review", "dos"),
        ]

    def test_rejects_missing_audio(self):
        for r in (None, {}, {"error": "sin audio"}, {**CLEAR, "oido": ""}):
            with self.assertRaises(ValueError):
                triage.verdict(r)
        for r in (
            {"accion": "cortar"},
            {"accion": "restaurar"},
            {"accion": "revisar"},
            {"duda": True},
            {"certeza": "media"},
        ):
            self.assertFalse(triage.verdict({**CLEAR, **r})["auto"])

    def test_live_stages_skip_cached_reviews(self):
        phases = []
        with patch.object(triage.astra, "request", return_value=CLEAR):
            for _ in range(2):
                triage.run(
                    self.p,
                    lambda *_: None,
                    threading.Event(),
                    phase=lambda i, k: phases.append((i, k)),
                )
        for index in range(2):
            self.assertEqual(
                [k for i, k in phases if i == index],
                ["prepare", "listen", "save", "done", "done"],
            )

    def test_cache_and_edit(self):
        def run():
            triage.run(self.p, lambda *_: None, threading.Event())

        with patch.object(triage.astra, "request", return_value=CLEAR) as api:
            run()
            run()
            self.assertEqual(api.call_count, 2)
            self.assertFalse(self.p.checked)
            self.assertEqual(self.p.spans, self.p.base)
            self.p.change(48000, 49000, False)
            self.assertIsNone(triage.cached(self.p, 0))
            self.assertTrue(triage.cached(self.p, 1)["auto"])
            run()
            self.assertEqual(api.call_count, 3)

    def test_conflict(self):
        self.p.queue[0] = (48000, 48000, "editorial", "duda")
        self.enterContext(patch.object(triage.astra, "HOME", self.root))
        (self.root / "astra").mkdir()
        with patch.object(
            triage.astra,
            "review",
            return_value={"accion": "cortar", "motivo": "Repetición"},
        ):
            row = triage.compare_previous(self.p, 0, triage.verdict(CLEAR))
            self.assertFalse(row["auto"])
            self.assertIn("conflict", row)

    def test_cancellation_and_auth_failure(self):
        stop = threading.Event()
        stop.set()
        with patch.object(
            triage.astra, "request", side_effect=ValueError("HTTP 401")
        ) as api:
            triage.run(self.p, lambda *_: None, stop, 1)
            self.assertFalse(api.called)
            stop.clear()
            triage.run(self.p, lambda *_: None, stop, 1)
            self.assertTrue(stop.is_set())
            api.assert_called_once()
            self.assertEqual(triage.results(self.p), [None, None])

    def test_named_project(self):
        p = self.p
        p.file = self.root / "obra.ncut"
        p.change(2, 500, False)
        reopened = Project(self.path, session=p.file)
        self.assertEqual(reopened.spans, p.spans)
        self.assertEqual(reopened.queue, [list(x) for x in p.queue])
        self.assertEqual(Project(self.path).spans, p.base)

    def test_breath_only_invalidates_nearby_listening(self):
        before = [triage.file(self.p, i) for i in range(2)]
        self.p.breath(49000, 52000)
        self.assertNotEqual(before[0], triage.file(self.p, 0))
        self.assertEqual(before[1], triage.file(self.p, 1))
        self.p.history(True)
        self.assertEqual(before[0], triage.file(self.p, 0))

    def test_partial_run_checks_only_pending_indices(self):
        events = []
        with patch.object(triage, "cached", return_value=CLEAR) as fetch:
            triage.run(
                self.p, lambda i, *_: events.append(i), threading.Event(), indices=(1,)
            )
        fetch.assert_called_once_with(self.p, 1)
        self.assertEqual(events, [1])


class ExactCuts(unittest.TestCase):
    """Astra names the audio to cut by numbered crudo words."""

    WORDS = [(20000, 22000, "y"), (22500, 24000, "le..."), (26000, 29000, "y"), (31000, 33000, "le")]

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(triage, "ROOT", self.root / "reviews"))
        self.enterContext(patch.object(triage.memory, "HOME", self.root / "learning"))
        path = self.root / "source.wav"
        sf.write(path, np.zeros(16000 * 18), 16000)
        self.p = Project(path)
        self.p.queue = [(20000, 33000, "duda", "y le y le")]
        self.enterContext(patch.object(triage, "words", return_value=self.WORDS))

    def test_word_ranges_and_gaps_become_intervals(self):
        cut = {**CLEAR, "accion": "cortar", "cortes": [{"desde": 0, "hasta": 1}, {"hueco": 2}]}
        with patch.object(triage.astra, "request", return_value=cut) as api:
            result = triage.listen(self.p, 0)
        self.assertIn("[1] le... 1.41", api.call_args[0][0])
        self.assertEqual(result["precisos"], [[20000, 26000 - 480], [29000 + 176, 31000 - 784]])
        for bad in ([{"desde": 3, "hasta": 9}], [{"hueco": "3"}], ["x"]):
            with patch.object(triage.astra, "request", return_value={**cut, "cortes": bad}):
                with self.assertRaises(ValueError):
                    triage.listen(self.p, 0)
        # A pause after the window's last word is not in the clip: ignored, not an error.
        with patch.object(triage.astra, "request", return_value={**cut, "cortes": [{"hueco": 3}]}):
            self.assertEqual(triage.listen(self.p, 0)["precisos"], [])

    def test_restores_name_only_the_missing_words(self):
        back = {**CLEAR, "accion": "restaurar", "recuperar": [{"desde": 1, "hasta": 1}]}
        with patch.object(triage.astra, "request", return_value=back):
            result = triage.listen(self.p, 0)
        self.assertEqual(result["precisos"], [[22500 - 320, 24000 + 320]])
        self.assertEqual(triage.suggested(self.p, 0, result), [])  # nothing was removed
        self.p.change(22000, 26000, False)
        self.assertEqual(triage.suggested(self.p, 0, result), [(22180, 24320)])
        self.p.edit_many([(22180, 24320)], True, index=0, machine=True)
        self.assertEqual(self.p.astra["0"], [(22180, 24320, 1)])
        self.assertEqual(self.p.machine_base(), [(0, 288000)])

    def test_only_certain_short_first_cuts_apply_alone(self):
        verdict = {**CLEAR, "accion": "cortar", "precisos": [[20000, 25520]]}
        self.assertEqual(triage.automatic(self.p, 0, verdict), [(20000, 25520)])
        for change in ({"certeza": "media"}, {"duda": True}, {"precisos": [[20000, 70000]]}, {"stale": True}):
            self.assertEqual(triage.automatic(self.p, 0, {**verdict, **change}), [])
        self.p.cut_many([(20000, 25520)], index=0, machine=True)
        self.assertEqual(self.p.astra, {"0": [(20000, 25520)]})
        self.assertNotIn("0", self.p.checked)
        self.assertEqual(Project(self.p.source).astra, {"0": [(20000, 25520)]})
        # Already cut, and never twice for the same review.
        self.assertEqual(triage.suggested(self.p, 0, verdict), [])
        self.assertEqual(triage.automatic(self.p, 0, {**verdict, "precisos": [[29000, 30000]]}), [])
        self.p.history(True)
        self.assertEqual(self.p.spans, self.p.base)
        self.assertEqual(self.p.astra, {"0": [(20000, 25520)]})

    def test_machine_edits_never_touch_confirmed_audio(self):
        verdict = {**CLEAR, "accion": "cortar", "precisos": [[20000, 25520]]}
        self.p.checked["5"] = [24000, 40000, "Revisado"]
        self.assertEqual(triage.automatic(self.p, 0, verdict), [])
        self.assertEqual(triage.outside(self.p, [(20000, 23000), (24500, 25000)]), [(20000, 23000)])

    def test_a_person_cuts_all_suggested_fragments_in_one_step(self):
        self.p.cut_many([(20000, 22000), (29176, 30216)], index=0)
        self.assertEqual(self.p.checked["0"], [20000, 30216, "Cortar"])
        self.assertEqual(self.p.astra, {})
        self.p.history(True)
        self.assertEqual((self.p.spans, self.p.checked), (self.p.base, {}))


class TriageFailures(unittest.TestCase):
    """Error handling: permanent errors stop at once, one bad answer fails one item."""

    def setUp(self):
        TriageTests.setUp(self)
        self.enterContext(patch.object(threading.Event, "wait", lambda *a: False))

    def test_permanent_error_uploads_once(self):
        stop = threading.Event()
        with patch.object(
            triage.astra, "request", side_effect=triage.astra.Unavailable("Sin saldo para la revisión de audio.")
        ) as api:
            triage.run(self.p, lambda *_: None, stop, 1)
        self.assertEqual(api.call_count, 1)
        self.assertTrue(stop.is_set())

    def test_malformed_session_answer_fails_only_its_item(self):
        answers = iter([{"accion": "mantener"}] * 3 + [CLEAR])
        seen = []
        stop = threading.Event()
        triage.run(self.p, lambda i, r, e: seen.append((i, bool(r), e)), stop, 1,
                   request=lambda prompt, audio: next(answers))
        self.assertFalse(stop.is_set())
        self.assertEqual(seen, [(0, False, "Sin evidencia auditiva válida"), (1, True, None)])

    def test_dead_session_stops_the_batch(self):
        calls = []

        def request(prompt, audio):
            calls.append(1)
            raise RuntimeError("Codex no responde.")

        stop = threading.Event()
        triage.run(self.p, lambda *_: None, stop, 1, request=request)
        self.assertEqual(len(calls), 1)
        self.assertTrue(stop.is_set())

    def test_pause_leaves_items_pending(self):
        seen, phases = [], []

        def request(prompt, audio):
            raise InterruptedError("Revisión pausada.")

        stop = threading.Event()
        triage.run(self.p, lambda *a: seen.append(a), stop, 1, request=request,
                   phase=lambda i, k: phases.append(k))
        self.assertEqual(seen, [])
        self.assertTrue(stop.is_set())
        self.assertNotIn("failed", phases)

    def test_failures_in_a_row_stop_the_batch(self):
        self.p.queue = [(48000 + 1000 * k, 48000 + 1000 * k, "review", "x") for k in range(6)]
        with patch.object(triage.astra, "request", side_effect=ValueError("HTTP 500")) as api:
            stop = threading.Event()
            triage.run(self.p, lambda *_: None, stop, 1, streak=2)
        self.assertTrue(stop.is_set())
        self.assertEqual(api.call_count, 6)  # 2 items x 3 attempts

    def test_manual_scan_with_no_findings_is_remembered(self):
        self.p.queue, self.p.scanned = [], True
        self.p.commit(self.p.spans, self.p.checked)
        again = Project(self.path)
        self.assertTrue(again.scanned)
        self.assertEqual(again.queue, [])


class ManualIdentity(unittest.TestCase):
    def test_touching_the_audio_keeps_the_project(self):
        import os

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "voz.wav"
        sf.write(path, np.zeros(16000), 16000)
        p = Project(path)
        p.change(100, 200, False)
        os.utime(path, ns=(1, 1))  # a copy without -p or a sync tool
        self.assertEqual(Project(path).spans, p.spans)
