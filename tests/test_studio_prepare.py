import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut.studio import prepare, triage
from narracut.studio.engine import Project, source_revision, verified_digest


class PrepareTests(unittest.TestCase):
    def test_a_cascade_run_opens_with_its_queue_and_words(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "obra"
        for folder in ("draft", "speech", "cascade"):
            (root / folder).mkdir(parents=True)
        source = root / "crudo.wav"
        sf.write(source, np.zeros(16000 * 4), 16000)
        sha = verified_digest(source, source_revision(source))
        (root / "draft" / "raw.json").write_text(json.dumps({"source": str(source), "source_sha256": sha, "frames": 64000}))
        (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 64000]]}))
        (root / "speech" / "utterances.json").write_text(json.dumps(
            {"parts": [{"a": 0, "b": 1, "text": "y le", "words": [[8000, 9000, "le"], [1000, 2000, "y"]]}]}))
        with (root / "cascade" / "pendientes.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unidad", "riesgo", "inicio_original_s", "fin_original_s", "posicion_montaje_s", "texto", "decision"])
            w.writerow(["1", "duda", "0.05", "0.6", "", "y le", ""])
        self.assertEqual(prepare.run(root), {"words": 2})
        p = Project(root)
        self.assertEqual(p.queue[0][:3], (800, 9600, "duda"))
        self.assertEqual(triage.words(p), [(1000, 2000, "y"), (8000, 9000, "le")])
        (root / "studio.json").write_text("{}")
        with self.assertRaises(FileExistsError):
            prepare.run(root)


if __name__ == "__main__":
    unittest.main()


class CascadeQueueColumns(unittest.TestCase):
    def test_interval_items_are_added_to_a_point_queue(self):
        from unittest.mock import patch

        from narracut.learning import breath_cuts

        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "obra"
        (root / "draft").mkdir(parents=True)
        source = root / "crudo.wav"
        sf.write(source, np.zeros(16000 * 4), 16000)
        sha = verified_digest(source, source_revision(source))
        (root / "draft" / "raw.json").write_text(json.dumps({"source": str(source), "source_sha256": sha, "frames": 64000}))
        (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 64000]]}))
        with (root / "pendientes.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unidad", "riesgo", "inicio_original_s", "posicion_montaje_s", "texto", "decision"])
            w.writerow(["1", "cascada", "0.5", "", "y le", ""])
        model = root / "m.json"
        model.write_text(json.dumps({"units_rate": 16000}))
        words = root / "u.json"
        words.write_text(json.dumps({"parts": []}))
        with patch.object(breath_cuts, "apply", return_value=([(0, 64000)], [], [(16000, 17000, 0.6, "sonido")])), \
                patch.object(breath_cuts, "gaps", return_value=[]):
            breath_cuts.run_apply(model, words, source, root, 0.0, 0.9, 0.5)
        p = Project(root)
        self.assertEqual([q[:3] for q in p.queue], [(8000, 8000, "cascada"), (16000, 16992, "sonido")])  # seconds rounded to ms
