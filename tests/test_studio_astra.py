import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut.studio import astra, memory
from narracut.studio.engine import Project, export


class StudioAstra(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(memory, "HOME", self.root / "learn"))
        self.enterContext(patch.object(astra, "HOME", self.root / "cache"))
        self.path = self.root / "test.wav"
        sf.write(
            self.path,
            np.tile(np.random.default_rng(123).normal(0, 0.1, 48000), 4),
            48000,
        )
        self.p = Project(self.path)

    def test_compare_cache_and_new_edit(self):
        args = self.p, 0, 48000, 2000, "libre", []
        with patch.object(
            astra, "request", return_value={"accion": "mantener", "motivo": "Correcto"}
        ) as api:
            self.assertIsNone(astra.review(*args, cache_only=True))
            one = astra.review(*args)
            self.assertLess(one["bytes"], 30000)
            self.assertEqual(astra.review(*args), one)
            api.assert_called_once()
            self.p.change(1000, 11000, False)
            astra.review(*args)
            self.assertEqual(api.call_count, 2)
            self.assertFalse(self.p.checked)
            astra.review(*args[:-1], ["review: conservar"])
            self.assertEqual(api.call_count, 3)

    def test_an_account_without_audio_is_skipped_and_a_real_refusal_is_not(self):
        def refusal(body):
            return urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(body))

        deaf = b'{"error":{"message":"Audio input is not supported by this model."}}'
        reply = io.BytesIO(json.dumps({"status": "completed", "model": astra.MODEL, "output": []}).encode())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "x"}), patch.object(astra.time, "sleep"), \
                patch.object(urllib.request.OpenerDirector, "open") as opened:
            opened.side_effect = [refusal(deaf), refusal(deaf), reply]
            self.assertEqual(astra.post([])["output"], [])
            opened.side_effect = [refusal(b"bad"), reply]
            with self.assertRaises(astra.Unavailable):
                astra.post([])
            opened.side_effect = lambda *_, **__: (_ for _ in ()).throw(refusal(deaf))
            with self.assertRaises(astra.Unavailable):
                astra.post([])

    def test_missing_audio(self):
        with (
            patch.object(astra, "request", return_value={"error": "sin audio"}),
            self.assertRaises(ValueError),
        ):
            astra.review(self.p, 0, 48000, 0, "libre", [])
        self.assertFalse(list(astra.HOME.rglob("*.json")))

    def test_learning_follows_undo(self):
        p = self.p
        p.change(12000, 24000, False)

        def suggestions():
            memory.sync(p)
            return memory.examples(p, 108000, 120000, "libre")

        self.assertEqual(suggestions(), ["libre: cortar"])
        self.assertFalse(memory.examples(p, 12000, 24000, "libre"))
        p.history(True)
        self.assertEqual(suggestions(), [])
        p.history(False)
        self.assertEqual(suggestions(), ["libre: cortar"])
        p.change(12000, 24000, True)
        self.assertEqual(suggestions(), [])

    def test_restore_and_keep(self):
        p = self.p
        p.base = p.spans = [(0, 12000), (24000, p.total)]
        p.change(12000, 24000, True)
        memory.sync(p)
        self.assertIn("libre: restaurar", memory.examples(p, 108000, 120000, "libre"))
        p.queue = [(60000, 72000, "review", "voz")]
        p.change(60000, 72000, index=0)
        memory.sync(p)
        self.assertIn("review: conservar", memory.examples(p, 156000, 168000, "review"))

    def test_light_export(self):
        out = self.root / "light.mp3"
        export(self.path, self.p.spans, 0, self.p.total, out)
        self.assertEqual(sf.info(out).frames, self.p.total)
        self.assertLess(out.stat().st_size, self.path.stat().st_size // 3)
