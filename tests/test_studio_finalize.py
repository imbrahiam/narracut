import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut.studio import finalize, triage
from narracut.studio.engine import Project, source_revision, verified_digest

KEEP = {"accion": "mantener", "certeza": "alta", "duda": False, "motivo": "bien", "oido": "y le"}


class FinalizeTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(triage, "ROOT", tmp / "triage"))
        self.enterContext(patch.object(triage.memory, "HOME", tmp / "learning"))
        root = self.root = tmp / "obra"
        (root / "draft").mkdir(parents=True)
        source = tmp / "crudo.wav"
        sf.write(source, np.zeros(16000 * 10), 16000)
        sha = verified_digest(source, source_revision(source))
        (root / "draft" / "raw.json").write_text(json.dumps({"source": str(source), "source_sha256": sha, "frames": 160000}))
        (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 160000]]}))
        words = [[16000 * k, 16000 * k + 8000, w] for k, w in enumerate(["y", "le...", "y", "le", "dijo", "que", "sí", "no"])]
        (root / "palabras.json").write_text(json.dumps({"rate": 16000, "words": words}))
        with (root / "pendientes.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unidad", "riesgo", "inicio_original_s", "posicion_montaje_s", "texto", "decision"])
            w.writerow(["1", "cascada", "1.0", "", "y le", ""])

    def test_accept_validate_and_story_reviews(self):
        answers = iter([
            {**KEEP, "accion": "cortar", "certeza": "media", "cortes": [{"desde": 0, "hasta": 1}]},
            KEEP,  # validation of the edited clip
            # The story review, heard after the queue changed, cuts the repeated words.
            {**KEEP, "accion": "cortar", "cortes": [{"desde": 2, "hasta": 3}]},
        ])
        story = {"problemas": [{"desde": 2, "hasta": 3, "tipo": "incompleta", "nota": "falta el final"}]}
        with patch.object(triage.astra, "request", side_effect=lambda *_: next(answers, KEEP)), \
                patch.object(finalize.astra, "ask", return_value=story):
            report = finalize.run(self.root, workers=1, log=lambda m: None)
        # The queue grew, so the project key changed: the log under the new key, which
        # Sona replays, holds the whole state, cuts made after the change included.
        from narracut.studio import collab

        p = Project(self.root)
        log = collab.Log(self.root / collab.FOLDER, "Astra", p.key)
        log.read()
        self.assertEqual(log.state(p.base)["spans"], [(31520, 32000), (63520, 160000)])
        p = finalize.share(self.root, p)
        self.assertEqual(sorted(e for v in p.astra.values() for e in v), [(0, 31520), (32000, 63520)])
        self.assertEqual([q[2] for q in p.queue], ["cascada", "trama"])
        self.assertEqual(report["open"], [])
        self.assertEqual(report["story"][0]["nota"], "incompleta · falta el final")
        self.assertTrue((self.root / "cierre.json").exists())

    def test_pauses_without_quota_and_resumes(self):
        def broke(*_):
            raise ValueError("Astra no disponible (HTTP 429).")

        with patch.object(triage.astra, "request", side_effect=broke), \
                patch.object(finalize.triage.time, "sleep", lambda *_: None):
            report = finalize.run(self.root, workers=1, log=lambda m: None)
        self.assertEqual(report["status"], "pausado")
        self.assertEqual(Project(self.root).astra, {})
        with patch.object(triage.astra, "request", return_value=KEEP), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            report = finalize.run(self.root, workers=1, log=lambda m: None)
        self.assertEqual(report["status"], "listo")
        self.assertEqual(len(json.loads((self.root / "cierre.json").read_text())["previous"]), 1)

    def test_one_malformed_answer_does_not_pause_the_run(self):
        bad = {**KEEP, "accion": "cortar", "cortes": [{"desde": 0, "hasta": 99}]}
        with patch.object(triage.astra, "request", return_value=bad), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}), \
                patch.object(triage.threading.Event, "wait", lambda *_: None):
            report = finalize.run(self.root, workers=1, log=lambda m: None)
        self.assertEqual(report["status"], "listo")
        self.assertEqual([x["index"] for x in report["open"]], [0])

    def test_when_astra_contradicts_itself_the_audio_stays(self):
        cut = {**KEEP, "accion": "cortar", "cortes": [{"desde": 0, "hasta": 1}]}
        back = {**KEEP, "accion": "restaurar", "recuperar": [{"desde": 0, "hasta": 1}]}
        answers = iter([cut, back, cut])  # cut, then restore, then the cut again

        with patch.object(triage.astra, "request", side_effect=lambda *_: next(answers, KEEP)), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            report = finalize.run(self.root, workers=1, log=lambda m: None, decide=True)
        p = finalize.share(self.root, Project(self.root))
        self.assertEqual(p.spans[0][0], 0)  # the audio came back and stayed
        applied = [a["accion"] for r in report["rounds"] for a in r["applied"]]
        self.assertEqual(applied, ["cortar", "restaurar"])

    def test_decided_cut_takes_the_remains_next_to_an_earlier_cut(self):
        p = finalize.share(self.root, Project(self.root))
        p.change(0, 26000, False)  # most of words 0..1 is gone already
        # Astra decides words 0..1 go: only the rest of that range is still heard.
        cut = {**KEEP, "accion": "cortar", "cortes": [{"desde": 0, "hasta": 1}]}
        with patch.object(triage.astra, "request", side_effect=[cut] + [KEEP] * 5), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            report = finalize.run(self.root, workers=1, log=lambda m: None, decide=True)
        p = finalize.share(self.root, Project(self.root))
        self.assertEqual(p.spans[0][0], 31520)  # the remains were cut
        self.assertEqual(report["open"], [])

    def test_a_decided_edit_already_done_counts_as_resolved(self):
        p = finalize.share(self.root, Project(self.root))
        p.change(0, 31520, False)  # exactly what Astra will ask for
        cut = {**KEEP, "accion": "cortar", "cortes": [{"desde": 0, "hasta": 1}]}
        with patch.object(triage.astra, "request", return_value=cut), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            report = finalize.run(self.root, workers=1, log=lambda m: None, decide=True)
        self.assertEqual(report["open"], [])
        self.assertTrue(triage.cached(finalize.share(self.root, Project(self.root)), 0)["auto"])

    def test_a_pause_past_the_last_word_is_ignored(self):
        listed = [[0, 100, "a"], [200, 300, "b"]]
        self.assertEqual(triage.cuts({"cortes": [{"hueco": 1}]}, listed, 16000), [])

    def test_people_keep_editing_while_astra_works(self):
        from narracut.studio import collab

        finalize.share(self.root, Project(self.root))  # Astra opened the shared log
        person = Project(self.root)
        person.attach(collab.Log(self.root / collab.FOLDER, "Brahiam", person.key))
        person.change(100000, 120000, False)
        with patch.object(triage.astra, "request", return_value=KEEP), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            finalize.run(self.root, workers=1, log=lambda m: None)
        person.merge()
        self.assertIn((0, 100000), person.spans)
        self.assertNotIn((0, 160000), person.spans)

    def test_decide_settles_every_review_without_a_person(self):
        # An earlier ordinary listening left it open ("revisar"): decide mode hears it again.
        with patch.object(triage.astra, "request", return_value={**KEEP, "accion": "revisar", "certeza": "media"}):
            triage.run(Project(self.root), lambda *_: None, __import__("threading").Event(), workers=1)
        prompts = []
        answers = iter([
            {**KEEP, "accion": "revisar"},  # not allowed: retried
            # Low certainty and a long cut still apply: nobody reviews after Astra.
            {**KEEP, "accion": "cortar", "certeza": "baja", "duda": True, "cortes": [{"desde": 0, "hasta": 3}]},
            {**KEEP, "certeza": "media", "duda": True},  # a decided keep is resolved
        ])

        def answer(prompt, _audio):
            prompts.append(prompt)
            return next(answers)

        with patch.object(triage.astra, "request", side_effect=answer), \
                patch.object(triage.time, "sleep", lambda *_: None):
            report = finalize.run(self.root, workers=1, log=lambda m: None, use_story=False, decide=True)
        self.assertIn("revisar no es una opción", prompts[0])
        p = finalize.share(self.root, Project(self.root))
        p.merge()
        self.assertEqual(p.astra, {"0": [(0, 64000 - 480)]})
        self.assertEqual(len(prompts), 3)
        self.assertEqual(report["open"], [])
        self.assertTrue(report["decide"])
        self.assertTrue(triage.cached(p, 0)["decidido"])

    def test_another_machine_takes_astras_verdicts_instead_of_paying_again(self):
        with patch.object(triage.astra, "request", return_value=KEEP), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            finalize.run(self.root, workers=1, log=lambda m: None)
        (shared,) = (self.root / "colaboracion").glob("Astra.*.escuchas")  # per device
        heard = shared.read_text().splitlines()
        self.assertEqual(len(heard), 1)
        # A second machine: its own empty cache, the same shared folder.
        other = self.root.parent / "otro-equipo"
        with patch.object(triage, "ROOT", other):
            p = finalize.share(self.root, Project(self.root))
            self.assertIsNone(triage.cached(p, 0))
            self.assertEqual(triage.adopt_shared(p, {}), 1)
            self.assertTrue(triage.cached(p, 0)["auto"])

            def never(*_):
                raise AssertionError("Astra was asked again")

            with patch.object(triage.astra, "request", side_effect=never), \
                    patch.object(finalize.astra, "ask", return_value={"problemas": []}):
                report = finalize.run(self.root, workers=1, log=lambda m: None)
        self.assertEqual(report["open"], [])

    def test_astras_work_reaches_the_relay_without_sona_open(self):
        import threading
        from http.server import ThreadingHTTPServer

        from narracut.studio import relay, sync

        with patch.object(relay, "DATA", self.root.parent / "relay"), \
                patch.object(relay.Handler, "log_message", lambda *_: None):
            token = relay.create()
            server = ThreadingHTTPServer(("127.0.0.1", 0), relay.Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                sync.write_config(self.root, url, token, True)
                cut = {**KEEP, "accion": "cortar", "cortes": [{"desde": 0, "hasta": 1}]}
                with patch.object(triage.astra, "request", side_effect=[cut] + [KEEP] * 5), \
                        patch.object(finalize.astra, "ask", return_value={"problemas": []}):
                    finalize.run(self.root, workers=1, log=lambda m: None, decide=True)
                files = sync.Relay(url, token).files()
            finally:
                server.shutdown()
                server.server_close()
        self.assertIn("colaboracion/Astra.jsonl", files)
        self.assertTrue(any(n.endswith(".escuchas") for n in files))
        self.assertIn("pendientes.csv", files)

    def test_a_stand_in_listener_keeps_what_astra_heard(self):
        with patch.object(triage.astra, "request", return_value=KEEP), \
                patch.object(finalize.astra, "ask", return_value={"problemas": []}):
            finalize.run(self.root, workers=1, log=lambda m: None)
        p = finalize.share(self.root, Project(self.root))
        before = triage.file(p, 0)
        with patch.object(triage.astra, "LISTENER", "gemini-x"):
            self.assertEqual(triage.file(p, 0), before)  # same verdict slot: not heard again
            self.assertTrue(triage.cached(p, 0)["auto"])

    def test_montage_words_follow_the_cuts(self):
        p = Project(self.root)
        p.change(0, 40000, False)
        self.assertEqual([w[2] for w in finalize.montage_words(p)][:2], ["le", "dijo"])


if __name__ == "__main__":
    unittest.main()
