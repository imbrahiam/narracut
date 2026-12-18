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
            KEEP,  # the story review, heard after the queue changed
            KEEP,
        ])
        story = {"problemas": [{"desde": 2, "hasta": 3, "tipo": "incompleta", "nota": "falta el final"}]}
        with patch.object(triage.astra, "request", side_effect=lambda *_: next(answers)), \
                patch.object(finalize.astra, "ask", return_value=story):
            report = finalize.run(self.root, workers=1, log=lambda m: None)
        p = Project(self.root)
        self.assertEqual(p.spans, [(32000 - 480, 160000)])
        self.assertEqual(p.astra, {"0": [(0, 31520)]})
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

    def test_montage_words_follow_the_cuts(self):
        p = Project(self.root)
        p.change(0, 40000, False)
        self.assertEqual([w[2] for w in finalize.montage_words(p)][:2], ["le", "dijo"])


if __name__ == "__main__":
    unittest.main()
