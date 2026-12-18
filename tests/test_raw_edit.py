import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.analysis.compare_edit import cover, score
from narracut.asr.literal import refine
from narracut.asr.refresh import shifted
from narracut.asr.utterances import levels, segments
from narracut.audio.edit_map import job_metadata, unchanged_pcm
from narracut.audio.raw_edit import assemble, auto, run, validate_choices
from narracut.audio.session import export
from narracut.review.listen import save


def parts(*texts):
    def make(i, text):
        a = 20 + i * 160
        return {
            "a": a,
            "b": a + 100,
            "text": text,
            "words": [
                [(a + 8 * j) * 240, (a + 8 * j + 7) * 240, w]
                for j, w in enumerate(text.split())
            ],
        }

    return [make(i, t) for i, t in enumerate(texts)]


class RawEditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wav = self.root / "fuente.wav"
        self.x = np.zeros((48000 * 2, 2), dtype="int16")
        self.x[4800:28800, 1] = 2940
        self.x[43200:67200, 0] = 1800
        sf.write(self.wav, self.x, 48000)
        self.asr = self.root / "asr.json"
        save(
            self.asr,
            {
                "source_sha256": digest(self.wav),
                "frames": len(self.x),
                "parts": parts("Abrió la puerta.", "Cerró la ventana."),
            },
        )

    def test_second_channel_and_nonoverlap(self):
        with sf.SoundFile(self.wav) as f:
            self.assertEqual(list(segments(levels(f))), [(0, 120), (180, 280)])

    def test_true_and_false_restarts(self):
        self.assertEqual(
            auto(parts("Cuando abrió la...", "Cuando abrió la puerta.")), {0: 0}
        )
        for texts in (
            ("¡No!", "¡No!"),
            ("Vuelve pronto.", "Vuelve pronto."),
            ("La niña se fue.", "La niña se quedó."),
            ("Solo un instante...", "Una llamada urgente.", "Solo un instante más."),
        ):
            self.assertEqual(auto(parts(*texts)), {})

    def test_restore_and_interior_cuts(self):
        p = parts("Uno dos tres")
        db = np.full(150, -62.0)
        self.assertEqual(
            assemble(p, db, {}, {"0": [240, 30000]}, [[4800, 6500]]),
            [(240, 4800), (6500, 30000)],
        )
        for choices in (
            {"overrides": {"1": 0}},
            {"overrides": {"0": 3}},
            {"overrides": {"0": True}},
            {"edges": {"0": [-1, None]}},
            {"internal": [[88, 1]]},
        ):
            with self.assertRaises(ValueError):
                validate_choices(p, choices, 36000)
        with self.assertRaises(ValueError):
            assemble(p, db, {0: 0}, {"0": [None, 30000]})

    def test_freeze_and_no_unrecognized_reaper_token(self):
        job = self.root / "job"
        run(self.wav, self.asr, job)
        meta = job_metadata(job)
        x, sr = sf.read(job / "edit.wav")
        sf.write(job / "voice.wav", x, sr, subtype="PCM_24")
        save(
            job / "audit.json",
            {
                "master_sha256": digest(job / "voice.wav"),
                "edit_sha256": meta["edit_sha256"],
            },
        )
        self.assertEqual(export(job), 2)
        text = (job / "voz.rpp").read_text()
        self.assertNotIn("RENDER_SETTINGS", text)
        self.assertEqual(text.count("<ITEM"), 3)
        with self.assertRaises(FileExistsError):
            run(self.wav, self.asr, job)
        (job / "plan.json").write_text("{}")
        with self.assertRaises(ValueError):
            job_metadata(job)

    def test_source_and_annotations_bound(self):
        wrong = self.root / "wrong.json"
        save(wrong, {"utterances_sha256": "wrong"})
        with self.assertRaises(ValueError):
            run(self.wav, self.asr, self.root / "job", wrong)
        self.x[0, 0] = 1
        sf.write(self.wav, self.x, 48000)
        with self.assertRaises(ValueError):
            run(self.wav, self.asr, self.root / "job")

    def test_reuse_requires_both_channels(self):
        a, b = self.root / "old", self.root / "new"
        run(self.wav, self.asr, a)
        decisions = self.root / "decisions.json"
        save(
            decisions,
            {
                "mode": "explicit",
                "utterances_sha256": digest(self.asr),
                "overrides": {"0": 0},
            },
        )
        run(self.wav, self.asr, b, decisions)
        samples, sr = sf.read(b / "edit.wav", dtype="int16")
        for value in [0, 1]:
            samples[500, 1] = value
            sf.write(b / "voice.wav", samples, sr)
            with sf.SoundFile(a / "edit.wav") as f, sf.SoundFile(b / "voice.wav") as g:
                offset = unchanged_pcm(a, b, f, g)
                shift = f.frames - g.frames
                self.assertEqual(
                    offset(shift + 400, shift + 520), -shift if not value else None
                )
                self.assertIsNone(offset(0, 400))

    def test_aggregate_counts_duplicate_reference_once(self):
        expected = cover([(0, 480), (0, 480)], 4, 960)
        actual = cover([(240, 960)], 4, 960)
        result = score(actual, expected, np.ones(4, dtype=bool))
        self.assertEqual(result["kept_active_pct"], 50)
        self.assertEqual(result["matching_active_pct"], 33.333)
        self.assertEqual(result["only_in_edit"]["seconds"], 0.01)

    def test_retry_alignment_and_shift(self):
        p = {
            "start": 0,
            "end": 8 * 48000,
            "text": "x" * 20,
            "unaligned": ["x"],
            "words": [],
            "alignment_error": "failed",
        }

        def segment(net, f, a, b):
            return {
                **p,
                "start": a,
                "end": b,
                "text": "Hola",
                "words": [{"start": a, "end": a + 400, "text": "Hola"}],
                "alignment_error": None,
                "unaligned": [],
            }

        sf.write(self.wav, np.zeros(8 * 48000), 48000)
        with (
            sf.SoundFile(self.wav) as f,
            patch("narracut.asr.literal.transcribe_part", side_effect=segment),
        ):
            result = refine(None, f, p)
        self.assertEqual(result["text"], "Hola Hola")
        updated = shifted(result, 120)
        self.assertEqual(
            updated["words"][1]["start"], result["retry_boundaries"][0] + 120
        )
        self.assertEqual(updated["end"], p["end"] + 120)

    def test_restart_report_is_on_the_master_clock(self):
        from narracut.review.restarts import repeats

        rows = [
            {"word": w, "start_frame": str(i * 4800), "end_frame": str(i * 4800 + 4000)}
            for i, w in enumerate(
                ["A", "su", "lado", "a", "su", "lado", "aparece", "alguien"]
            )
        ]
        found = list(repeats(rows))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["restart_frame"], 14400)
        self.assertEqual(found[0]["end_frame"], 28000)
        rows[3]["start_frame"] = str(8 * 48000)
        self.assertEqual(list(repeats(rows[:4])), [])

    def test_raw_delivery_rejects_incomplete_master_review(self):
        from narracut.audio.delivery import raw_review

        job = self.root / "test"
        run(self.wav, self.asr, job)
        meta = job_metadata(job)
        audit = {
            "frames": meta["frames"],
            "master_sha256": "master",
            "rate": 48000,
            "edit_sha256": meta["edit_sha256"],
        }
        save(
            job / "voice-local.json",
            {"frames": audit["frames"], "rate": 48000, "sha256": "master", "local": []},
        )
        with self.assertRaisesRegex(ValueError, "Incomplete master review"):
            raw_review(job, audit, job)
