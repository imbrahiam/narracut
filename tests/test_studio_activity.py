import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from narracut.studio import activity


class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(activity, "ROOT", self.root / "tasks"))
        self.source = self.root / "source.wav"
        self.source.touch()

    def test_concurrent_stages_are_isolated_by_recording(self):
        other = self.root / "another.wav"
        other.touch()

        @activity.track("encode")
        def encode(source):
            rows = activity.tasks(source, 0)
            self.assertEqual({r["stage"] for r in rows.values()}, {"encode", "literal"})
            self.assertTrue(all(r["status"] == "running" for r in rows.values()))
            self.assertFalse(activity.tasks(other, 0))

        @activity.track("literal")
        def transcribe(source):
            encode(source)

        transcribe(source=self.source)
        self.assertTrue(
            all(r["status"] == "done" for r in activity.tasks(self.source, 0).values())
        )
        self.assertFalse(activity.tasks(self.source, time.time() + 1))

    def test_model_by_digest_and_failure(self):
        digest = "a" * 64
        (self.root / "encoder.json").write_text(json.dumps({"source": digest}))
        activity.identify(self.source, digest)

        @activity.track("predict", "folder")
        def infer(folder):
            raise ValueError("private test message")

        with self.assertRaises(ValueError):
            infer(self.root)
        result = list(activity.tasks(self.source, 0).values())
        self.assertEqual(result[0]["status"], "error")
        self.assertNotIn("private", str(result))

    def test_progress_and_lost_worker(self):
        @activity.track("literal")
        def run(source):
            with patch.object(
                activity.time, "monotonic", return_value=time.monotonic() + 1
            ):
                activity.progress(1, 4)
            self.assertEqual(next(iter(activity.tasks(source, 0).values()))["pct"], 25)
            with patch.object(activity.time, "time", return_value=time.time() + 125):
                self.assertEqual(
                    next(iter(activity.tasks(source, 0).values()))["status"], "stale"
                )

        run(self.source)
