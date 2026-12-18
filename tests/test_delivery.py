import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from narracut.audio.delivery import coverage, deliver
from narracut.audio.session import map_markers


class DeliveryTests(unittest.TestCase):
    def test_markers_follow_removals_and_restorations(self):
        original = [(6, "inside"), (12, "after"), (20, "end")]
        self.assertEqual(
            map_markers(original, [[5, 10, "cut"], [15, 15, "restore", [50, 53]]]),
            [(5, "cut"), (5, "inside"), (7, "after"), (10, "restore"), (18, "end")],
        )

    def test_combined_review_requires_exact_gaps_and_audio(self):
        audio = SimpleNamespace(frames=20, samplerate=10)
        prior = {
            "sha256": "a",
            "frames": 20,
            "rate": 10,
            "mode": "qa",
            "parts": [{"start": 0, "stop": 8, "model": "prior"}],
            "covered_frames": 8,
            "pending": [[8, 20]],
        }
        part = {"start": 8, "stop": 20, "sha256": "a", "observation": "NADA"}
        local = {
            "sha256": "a",
            "frames": 20,
            "rate": 10,
            "config": {"model": "local"},
            "local": [part],
        }
        self.assertEqual(coverage(prior, local, audio, "a")["local_frames"], 12)
        for update in (
            {"start": 9},
            {"stop": 19},
            {"sha256": "x"},
            {"observation": " "},
        ):
            with self.assertRaises(ValueError):
                coverage(prior, {**local, "local": [{**part, **update}]}, audio, "a")

    def test_never_overwrite_and_no_incomplete_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileExistsError):
                deliver(root, root, root)
            with self.assertRaises(FileNotFoundError):
                deliver(root, root, root / "out")
            self.assertEqual(list(root.iterdir()), [])

    def test_local_cache_checks_stereo_context(self):
        import json

        import numpy as np
        import soundfile as sf

        from narracut import digest
        from narracut.review.local_qa import unchanged

        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            job = parent / "new"
            job.mkdir()
            pcm = np.zeros((42, 2), dtype=np.int16)
            sf.write(parent / "edit.wav", pcm, 48000)
            sha = digest(parent / "edit.wav")
            part = {
                "origin": 10,
                "start": 12,
                "stop": 27,
                "end": 29,
                "observation": "NADA",
                "sha256": sha,
            }
            (parent / "edit-local.json").write_text(
                json.dumps({"config": {}, "sha256": sha, "local": [part]})
            )
            (job / "revision.json").write_text(
                json.dumps({"cuts": [[0, 2, "intro"]], "parent": str(parent)})
            )
            for sample in (0, 1):
                pcm[28, 1] = sample
                path = job / "edit.wav"
                sf.write(path, pcm[2:], 48000)
                result = unchanged(job, "edit", {}, digest(path), sf.info(path))
                self.assertEqual([r["start"] for r in result], [] if sample else [10])
