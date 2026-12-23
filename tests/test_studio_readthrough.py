import csv
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut.studio import finalize, readthrough, triage
from narracut.studio.engine import Project, source_revision, verified_digest

SPOKEN = ["Y", "él...", "Y", "él", "salta", "ok", "la", "valla.", "Luego", "corre."]


class ReadthroughTests(unittest.TestCase):
    """Ten one-second words. The local plan kept all of them and flagged the first."""

    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(triage, "ROOT", tmp / "triage"))
        self.enterContext(patch.object(triage.memory, "HOME", tmp / "learning"))
        root = self.root = tmp / "obra"
        (root / "draft").mkdir(parents=True)
        source = tmp / "crudo.wav"
        rng = np.random.default_rng(0)
        sf.write(source, rng.normal(0, 0.05, 16000 * 10), 16000)
        sha = verified_digest(source, source_revision(source))
        (root / "draft/raw.json").write_text(json.dumps({"source": str(source), "source_sha256": sha, "frames": 160000}))
        (root / "draft/plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 160000]]}))
        words = [[16000 * k, 16000 * k + 12000, w] for k, w in enumerate(SPOKEN)]
        (root / "palabras.json").write_text(json.dumps({"rate": 16000, "words": words}))
        with (root / "pendientes.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unidad", "riesgo", "inicio_original_s", "posicion_montaje_s", "texto", "decision"])
            w.writerow(["1", "cascada", "1.0", "", "él", ""])
        self.calls, self.joins, self.levels = [], [], []

    def astra(self, one=(), two=(), problems=()):
        """Answers of the first pass, the second and the last listen."""

        def request(prompt, audio, effort="low"):
            self.assertTrue(audio)
            if "UN empalme" in prompt:
                self.joins.append(prompt)
                return {"oido": "x", "fallo": "ninguno", "gravedad": self.levels.pop(0) if self.levels else 0}
            self.calls.append(prompt)
            if "MONTAJE FINAL" in prompt:
                return {"problemas": list(problems)}
            found = two if "Cuidado con las uniones" in prompt else one
            return found if isinstance(found, dict) else {"quitar": [list(r) for r in found]}

        return patch.object(readthrough.astra, "request", side_effect=request)

    def close(self):
        return finalize.run(self.root, workers=1, log=lambda m: None, decide=True, read=True)

    def heard(self):
        p = Project(self.root)
        p = finalize.share(self.root, p)
        return [SPOKEN[i] for i in np.flatnonzero(readthrough.heard_words(triage.words(p), p.spans))], p

    def test_only_what_both_passes_cut_goes_and_the_doubt_is_queued(self):
        retake = (0, 1, "comienzo", 99)
        with self.astra([retake, (5, 5, "ruido", 90)], [retake]):
            report = self.close()
        kept, p = self.heard()
        self.assertEqual(kept, SPOKEN[2:])
        self.assertEqual([(q[2], "ok" in q[3]) for q in p.queue], [("cascada", False), ("lectura", True)])
        self.assertEqual([x["index"] for x in report["open"]], [1])  # the local flag is settled
        self.assertEqual(report["status"], "listo")

    def test_the_last_listen_cuts_and_restores(self):
        problems = [{"tipo": "ajeno", "quitar": [[5, 5]], "recuperar": [], "certeza": 99, "oido": "ok"},
                    {"tipo": "falta", "quitar": [], "recuperar": [[8, 8]], "certeza": 60, "oido": "corre"}]
        with self.astra([(0, 1, "comienzo", 99), (8, 8, "aparte", 80)], [(0, 1, "comienzo", 99), (8, 8, "aparte", 80)],
                        problems):
            self.close()
        kept, p = self.heard()
        self.assertEqual(kept, [w for w in SPOKEN[2:] if w != "ok"])
        self.assertEqual([q[3] for q in p.queue[1:]], ["falta · corre"])  # only the uncertain fix

    def test_audio_a_person_edited_stays_as_they_left_it(self):
        from narracut.studio import collab

        finalize.share(self.root, Project(self.root))
        person = Project(self.root)
        person.attach(collab.Log(self.root / collab.FOLDER, "Brahiam", person.key))
        person.change(16000 * 6, 16000 * 7, False)  # «la» goes, by hand
        person.change(0, 16000 * 2, True, index=0)  # and the first words were heard and confirmed
        with self.astra([(0, 1, "comienzo", 99), (5, 5, "ruido", 99)], [(0, 1, "comienzo", 99), (5, 5, "ruido", 99)]):
            self.close()
        kept, p = self.heard()
        self.assertEqual(kept, [w for w in SPOKEN if w not in ("ok", "la")])
        self.assertEqual(len(p.checked), 1)  # the confirmed review is still there

    def test_a_quota_stop_keeps_the_answers_and_resumes(self):
        with patch.object(readthrough.astra, "request", side_effect=readthrough.astra.Unavailable("Sin saldo")):
            self.assertEqual(self.close()["status"], "pausado")
        self.assertEqual(self.heard()[0], SPOKEN)
        with self.astra([(0, 1, "comienzo", 99)], [(0, 1, "comienzo", 99)]):
            self.assertEqual(self.close()["status"], "listo")
            asked = len(self.calls)
            self.close()  # nothing changed: every answer is cached
        self.assertEqual(len(self.calls), asked)
        self.assertEqual(self.heard()[0], SPOKEN[2:])

    def test_one_pass_alone_never_cuts(self):
        with self.astra({"quitar": "nada"}, [(0, 1, "comienzo", 99)]):
            report = self.close()
        kept, p = self.heard()
        self.assertEqual(kept, SPOKEN)
        self.assertIn("Y él...", p.queue[report["open"][0]["index"]][3])

    def test_without_any_usable_answer_the_stretch_is_queued_whole(self):
        with self.astra({"quitar": "nada"}, {"quitar": "nada"}):
            self.close()
        kept, p = self.heard()
        self.assertEqual(kept, SPOKEN)
        self.assertTrue(any("sin leer" in q[3] for q in p.queue))

    def test_a_join_that_clips_a_word_is_cut_elsewhere(self):
        self.levels = [3, 1]  # the first way sounds bad, the second is fine
        with self.astra([(4, 5, "ruido", 99)], [(4, 5, "ruido", 99)]):
            self.close()
        self.assertEqual(len(self.joins), 2)
        p = self.heard()[1]
        ways = readthrough.placements(p, triage.words(p), 4, 5)
        (cut,) = p.astra["lectura"]
        self.assertEqual(tuple(cut), ways[1])

    def test_a_join_that_stays_bad_is_queued(self):
        self.levels = [3] * 8
        with self.astra([(4, 5, "ruido", 99)], [(4, 5, "ruido", 99)]):
            report = self.close()
        self.assertIn("empalme dudoso", report["open"][0]["texto"])

    def test_a_stretch_of_the_last_listen_without_answer_is_tried_again(self):
        self.enterContext(patch.object(triage.time, "sleep", lambda *_: None))
        with self.astra(problems=["roto"]):
            self.assertEqual(len(self.close()["open"]), 1)
            asked = len(self.calls)
            self.assertEqual(len(self.close()["open"]), 1)
        self.assertGreater(len(self.calls), asked)

    def test_a_confirmed_doubt_does_not_come_back(self):
        with self.astra([(5, 5, "ruido", 90)]):
            self.close()
            p = self.heard()[1]
            a, b = p.queue[1][:2]
            p.change(a, b, True, index=1)
            report = self.close()
        self.assertEqual(report["open"], [])
        self.assertEqual(len(self.heard()[1].queue), 2)

    def test_people_and_their_sessions_survive_a_read_through(self):
        """Doubts never change the project's key: a person with the montage open keeps
        editing it, and their saved session still opens."""
        from narracut.studio import collab

        finalize.share(self.root, Project(self.root))
        person = Project(self.root)
        person.attach(collab.Log(self.root / collab.FOLDER, "Mark", person.key))
        session = self.root / "colaboracion/Mark.studio.json"
        person.file, person.version = session, None
        person.change(16000 * 9, 16000 * 10, False)
        with self.astra([(0, 1, "comienzo", 99), (5, 5, "ruido", 90)], [(0, 1, "comienzo", 99)]):
            self.close()
        person.change(16000 * 8, 16000 * 9, False)  # made without having seen Astra's work
        self.assertEqual(Project(self.root).key, person.key)
        again = Project(self.root, session=session)
        again.attach(collab.Log(self.root / collab.FOLDER, "Mark", again.key))
        kept = [SPOKEN[i] for i in np.flatnonzero(readthrough.heard_words(triage.words(again), again.spans))]
        self.assertEqual(kept, SPOKEN[2:8])
        self.assertEqual(again.queue[1][2], "lectura")

    def test_a_cut_word_is_never_heard_and_its_neighbours_always_are(self):
        words = [[k * 700, k * 700 + 650, str(k)] for k in range(200)]  # 40 ms words
        (self.root / "palabras.json").write_text(json.dumps({"rate": 16000, "words": words}))
        p = Project(self.root)
        listed = triage.words(p)
        keep = np.random.default_rng(1).random(200) > 0.4
        spans = readthrough.simulated(p, listed, keep, [])
        self.assertTrue((readthrough.heard_words(listed, spans) == keep).all())

    def test_the_local_reader_cuts_what_it_is_sure_of_and_queues_its_doubts(self):
        from narracut.learning import reader

        chance = np.array([1, 1, 0, 0, 0, 0.7, 0, 0, 0, 0])
        with patch.object(reader, "predict", return_value=(chance, {"thresholds": {"cut": 0.99, "doubt": 0.5}})):
            report = finalize.run(self.root, log=lambda m: None, decide=True, read=True, local=Path("lector"))
        kept, p = self.heard()
        self.assertEqual(kept, SPOKEN[2:])
        self.assertEqual([p.queue[x["index"]][3] for x in report["open"]], ["duda entre cortar y dejar · ok"])

    def test_reader_thresholds_leave_the_uncertain_middle(self):
        from narracut.learning import reader

        p = np.array([0.99, 0.98, 0.9, 0.8, 0.4, 0.3, 0.1])
        y = np.array([1, 1, 0, 1, 1, 0, 0])
        found = reader.thresholds(p, y, precision=0.95, recall=1.0)
        self.assertEqual((found["cut"], found["doubt"]), (0.98, 0.4))
        self.assertEqual(reader.blocks(np.array([-1, 0, 1, 0, 1, -1]), 2), [(1, 3), (3, 5)])

    def test_passes_that_contradict_each_other_change_nothing(self):
        words = [[k * 1000, k * 1000 + 800, f"w{k}"] for k in range(150)]
        (self.root / "palabras.json").write_text(json.dumps({"rate": 16000, "words": words}))
        with self.astra([(0, 59, "comienzo", 99)], [(20, 79, "comienzo", 99)]):
            report = self.close()
            self.assertEqual(report["status"], "inestable")
            p = finalize.share(self.root, Project(self.root))
            self.assertEqual(p.spans, p.base)
            self.assertEqual([q[2] for q in p.queue], ["cascada"])
            asked = len(self.calls)
            self.close()
        self.assertEqual(len(self.calls), 2 * asked)  # the bad answers were not kept
        with self.astra([(0, 59, "comienzo", 99)], [(0, 59, "comienzo", 99)]):
            self.assertEqual(self.close()["status"], "listo")

    def test_ranges_outside_the_window_are_clipped_or_dropped(self):
        self.assertEqual(readthrough.ranges([[0, 9, "x"]], 3, 5), [(3, 5)])
        self.assertEqual(readthrough.ranges([[0, 9]], 3, 5, clip=False), [])
        with self.assertRaises(triage.Invalid):
            readthrough.ranges([["a", 1]], 0, 5)

    def test_every_word_is_decided_once_per_pass(self):
        with patch.object(readthrough, "WINDOW", 4), patch.object(readthrough, "PASSES",
                [(o // 100, a, j) for o, a, j in readthrough.PASSES]), self.astra():
            self.close()
        for second in (False, True):
            seen = []
            for prompt in self.calls:
                if "MONTAJE FINAL" not in prompt and ("Cuidado con las uniones" in prompt) == second:
                    a, b = map(int, re.search(r"de la (\d+) a la (\d+)", prompt).groups())
                    seen += range(a, b + 1)
            self.assertEqual(sorted(seen), list(range(10)))


if __name__ == "__main__":
    unittest.main()
