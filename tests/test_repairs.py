import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest, write_spans
from narracut.asr.utterances import validate_timing
from narracut.audio.raw_edit import assemble, auto, pad
from narracut.learning.evaluate_repairs import counts
from narracut.learning.guard import guard
from narracut.learning.policy import labels, metrics, threshold_for
from narracut.learning.repairs import (
    annotations,
    features,
    fit,
    gaps,
    predict,
    propose,
    quiet_edge,
    validation,
)
from narracut.learning.splice import select
from narracut.review.audit_voice import verify_edges
from narracut.review.listen import save
from tests.test_raw_edit import parts


class ProtectedCuts(unittest.TestCase):
    def test_complete_phrase_and_short_unknown(self):
        self.assertEqual(
            auto(parts("Cerró la puerta.", "La puerta estaba abierta.")), {}
        )
        unknown = {"a": 140, "b": 155, "text": "", "words": []}
        self.assertEqual(auto([unknown]), {})
        a, b = parts("Cuando abrió la...", "Cuando abrió la puerta.")
        self.assertEqual(auto([a, unknown, b]), {})
        self.assertEqual(auto([a, b]), {0: 0})

    def test_keep_replacement_if_it_is_cut_later(self):
        self.assertEqual(
            auto(
                parts(
                    "Una vez en Madrid...",
                    "Una vez en Madrid por la tarde...",
                    "por la tarde regresó.",
                )
            ),
            {1: 4},
        )

    def test_soft_onset_and_voiced_edges(self):
        self.assertEqual(pad(np.full(34, -40.0), 9, 34), 34)
        db = np.full(120, -20.0)
        self.assertIsNone(quiet_edge(db, 4800))
        self.assertIsNone(select(db, 4800, 0, np.zeros(9)))
        db[21] = -50
        self.assertEqual(select(db, 4800, 1, np.zeros(9)), 5160)

    def test_invalid_asr_offsets(self):
        p = parts("hola mundo")[0]
        validate_timing(p, 30000)
        for w in [
            [(1, 1, "a")],
            [(4800, 5100, "a"), (5000, 5900, "b")],
            [(4800, 30001, "a")],
        ]:
            with self.assertRaises(ValueError):
                validate_timing({**p, "words": w}, 30000)

    def test_residual_and_cross_utterance(self):
        p = parts("hola", "mundo")
        db = np.full(320, -62.0)
        with self.assertRaises(ValueError):
            assemble(p, db, {}, {"0": [240, 30000]}, [[4800, 29600]])
        with self.assertRaises(ValueError):
            assemble(p, db, {}, {"0": [240, 28000]}, [[4800, 27600]])
        p[1]["a"] = 122
        with self.assertRaises(ValueError):
            assemble(p, db, {}, internal=[[23800, 30000]])

    def test_short_active_gap_and_guard(self):
        p = parts("uno dos", "")
        p[0]["words"][1][0:2] = [65 * 240, 75 * 240]
        db = np.full(300, -60.0)
        db[28:56] = -18.0
        self.assertEqual(list(gaps(p[0], db)), [(27 * 240, 65 * 240)])
        choices = {"overrides": {"0": 1, "1": 0}}
        edited, veto = guard(p, db, choices)
        self.assertFalse(edited["overrides"])
        self.assertEqual(veto, {"0": "active_gap", "1": "unaligned"})
        db[28:62] = -18.0
        self.assertEqual(guard(p, db, choices)[1]["0"], "voiced")
        db[28:62] = -60.0
        self.assertEqual(guard(p, db, choices)[0]["overrides"], {"0": 1})
        self.assertEqual(len(choices["overrides"]), 2)

    def test_fade_corruption_even_when_endpoint_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sf.write(root / "raw.wav", np.full((2200, 2), -1200, dtype=np.int16), 48000)
            with sf.SoundFile(root / "raw.wav") as f:
                write_spans(root, f, [(300, 1800)])
                with sf.SoundFile(root / "edit.wav", "r+") as edit:
                    verify_edges(f, edit, 300, 1800, 0, 1500, 144)
                    edit.seek(10)
                    edit.write(np.array([[420, 17]], dtype=np.int16))
                    with self.assertRaisesRegex(ValueError, "Fade PCM"):
                        verify_edges(f, edit, 300, 1800, 0, 1500, 144)


class RepairLearning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.asr = self.root / "asr.json"
        self.training = self.root / "training.json"
        self.spec = {
            "frames": 180000,
            "source_sha256": "A",
            "parts": parts(
                "ya de de vuelta", "y y terminó", "muy muy bien", "sí sí claro"
            ),
        }
        save(self.asr, self.spec)
        self.rows = [
            {
                "unit": 0,
                "first": 1,
                "resume": 2,
                "action": "remove",
                "cut": [6720, 8640],
            },
            {
                "unit": 1,
                "first": 0,
                "resume": 1,
                "action": "remove",
                "cut": [43200, 45120],
            },
            {"unit": 2, "first": 0, "resume": 1, "action": "keep"},
            {"unit": 3, "first": 0, "resume": 1, "action": "keep"},
        ]
        save(
            self.training,
            {
                "source": "A",
                "utterances": digest(self.asr),
                "session": "recording-1",
                "rows": self.rows,
            },
        )

    def test_neighbor_blanks_duplicates(self):
        first = self.rows[0]
        self.assertEqual(
            len(list(annotations(self.spec, {"rows": [first, {"action": ""}]}))), 1
        )
        for rows in (
            [first, first],
            [{**first, "cut": [4800, 8640]}],
            [{**first, "cut": [6720, 9800]}],
            [{**first, "action": "keep"}],
        ):
            with self.assertRaises(ValueError):
                list(annotations(self.spec, {"rows": rows}))

    def test_model_reproducible_and_rejects_excerpt_session(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for d in ["a", "b"]:
                fit(self.asr, self.training, self.root / d)
        self.assertEqual(
            digest(self.root / "a/model.json"), digest(self.root / "b/model.json")
        )
        save(self.root / "frozen.json", {"source": "B"})
        save(self.root / "boundary-blend.json", {})
        other = self.root / "other.json"
        save(other, {**self.spec, "source_sha256": "B"})
        with self.assertRaisesRegex(ValueError, "overlap"):
            predict(
                self.root / "other.wav",
                other,
                self.root,
                self.root / "a",
                " RECORDING-1 ",
                self.root / "out",
            )

    def test_restart_context_limits_short_pauses_and_preserves_legacy_inputs(self):
        part = parts("de de vuelta")[0]
        old = features(part, 0, 1)
        new = features(part, 0, 1, 2)
        self.assertEqual(len(old), 9)
        self.assertEqual(new[:9], old)
        self.assertEqual(new[9:], [0.1, True])
        part["words"][1][0] += 4800
        part["words"][1][1] += 4800
        self.assertEqual(features(part, 0, 1, 2)[9], 1)
        self.assertFalse(features(parts("muy muy bien")[0], 0, 1, 2)[10])
        self.assertTrue(features(parts("el río el río corre")[0], 0, 2, 2)[10])
        with self.assertRaisesRegex(ValueError, "version"):
            features(part, 0, 1, 3)

    def test_v2_fit_and_prediction_keep_acoustic_guard(self):
        with contextlib.redirect_stdout(io.StringIO()):
            fit(self.asr, self.training, self.root / "v2", version=2)
        model = json.loads((self.root / "v2/model.json").read_text())
        self.assertEqual(model["version"], 2)
        self.assertEqual(len(model["model"]["mean"]), 11)
        self.assertEqual(model["leave_one_utterance_out"]["folds"], 4)
        self.assertTrue(0 <= model["leave_one_block_out"]["brier"] <= 1)
        model["threshold"] = 0
        result, _ = propose(
            self.spec["parts"], np.full(800, -15.0), {"overrides": {}}, model
        )
        self.assertFalse(result["internal"] or result["edges"])

    def test_unusable_group_does_not_fall_back_to_rowwise_validation(self):
        x = np.eye(4)
        y = np.array([1, 1, 0, 0])
        self.assertIsNone(validation(x, y, np.array([1, 1, 2, 2])))
        self.assertEqual(validation(x, y, np.array([1, 2, 1, 2]))["folds"], 2)

    def test_internal_and_prefix_recovery(self):
        db = np.full(800, -60.0)
        p = self.spec["parts"][:2]
        # Widen the lead-in to provide the minimum 50 ms of retained audio.
        p[0]["a"] = 15
        model = {
            "model": {"mean": [0] * 9, "scale": [1] * 9, "coef": [10] + [0] * 9},
            "offsets": [0, 0],
            "threshold": 0.8,
        }
        result, review = propose(p, db, {"overrides": {}}, model)
        self.assertEqual([r[1] for r in review], ["internal", "prefix"])
        spans = assemble(p, db, {}, result["edges"], result["internal"])
        units = np.array(
            [
                [i, j, a, b]
                for i, part in enumerate(p)
                for j, (a, b, _) in enumerate(part["words"])
            ]
        )
        np.testing.assert_array_equal(labels(units, spans), [0, 1, 0, 0, 1, 0, 0])
        blocked, _ = propose(p, np.full(800, -20.0), {"overrides": {}}, model)
        self.assertFalse(blocked["internal"] or blocked["edges"])

    def test_unknown_and_partial_edges(self):
        units = np.array([[0, 0, 0, 100], [0, 1, 100, 200], [0, 2, 200, 300]])
        truth = np.array([1, -1, 0])
        spans = [(220, 300)]
        self.assertEqual(
            counts(labels(units, spans), truth)["pessimistic_precision"], 0.5
        )
        self.assertEqual(
            counts(labels(units, spans, whole=True), truth)["partial_on_kept"], 1
        )
        self.assertEqual(
            metrics(units, truth, np.array([True, True, False]))["masked_dropped"], 1
        )

    def test_small_flawless_calibration_is_insufficient(self):
        u = np.column_stack([np.arange(2000), np.zeros(2000)])
        p = np.ones(2000)
        self.assertGreater(threshold_for(u[:50], p[:50], p[:50]), 1)
        self.assertEqual(threshold_for(u, p, p), 0.5)
        self.assertGreater(threshold_for(u, np.full(2000, -1), p), 1)

    def test_raw_template_excludes_answers_and_refuses_overwrite(self):
        from narracut.learning.annotate_repairs import template
        from narracut.learning.verifier import read

        out = self.root / "blank.json"
        template(self.asr, "new recording", out)
        doc = read(out)
        self.assertEqual(len(doc["rows"]), 4)
        self.assertFalse(list(annotations(self.spec, doc)))
        with self.assertRaises(FileExistsError):
            template(self.asr, "new recording", out)


class ContextEvidence(unittest.TestCase):
    def test_no_generic_removal_of_emphasis_or_comment(self):
        from narracut.learning.context_repairs import isolated_asides

        p = parts("Mientras tanto...", "Me equivoqué.", "Mientras tanto llega ella.")
        alt = ["mientrastanto", "meequivoque", "mientrastantollegaella"]
        db = np.full(470, -60.0)
        self.assertFalse(list(isolated_asides(p, alt, {}, db)))
        self.assertEqual(
            list(isolated_asides(p, alt, {"0": 0}, db)), [(1, 1, "between_retries")]
        )
        p[-1]["text"] = "Ella llegó."
        self.assertFalse(list(isolated_asides(p, alt, {"0": 0}, db)))

    def test_technical_aside_requires_isolation_and_active_gap(self):
        from narracut.learning.context_repairs import isolated_asides

        p = parts("Anterior.", "¿Cómo les estoy?", "Siguiente.")
        p[-1]["a"] += 55
        p[-1]["b"] += 55
        p[1]["words"] = p[1]["words"][:1]
        p[1]["words"][0][:2] = [220 * 240, 280 * 240]
        db = np.full(500, -60.0)
        alt = ["anterior", "semefuelavoz", "siguiente"]
        self.assertFalse(list(isolated_asides(p, alt, {}, db)))
        db[181:207] = -14
        self.assertEqual(
            list(isolated_asides(p, alt, {}, db)), [(1, 1, "technical_aside")]
        )
        alt[1] = "eldijosemefuelavoz"
        self.assertFalse(list(isolated_asides(p, alt, {}, db)))

    def test_repeated_prefix_requires_second_reading(self):
        from narracut.learning.context_repairs import refine

        p = parts("La ca- la casa roja")
        db = np.full(150, -60.0)
        base = {"overrides": {}, "edges": {}, "internal": []}
        row = {
            "reason": "review",
            "unit": 0,
            "first": 0,
            "resume": 2,
            "a": 4800,
            "b": 8640,
            "score": 0.75,
        }
        self.assertFalse(refine(p, ["lacasaroja"], base, [row], db)[1])
        result, events = refine(p, ["lacalacasaroja"], base, [row], db)
        self.assertEqual(result["edges"], {"0": [8640, None]})
        self.assertEqual(len(events), 1)
        self.assertFalse(base["edges"])


class CollapsedTakeTests(unittest.TestCase):
    @staticmethod
    def decoded(text):
        return {
            "text": text,
            "words": [{"text": w} for w in text.split()],
            "alignment_error": None,
            "unaligned": [],
        }

    def test_split_requires_quiet_and_two_active_sides(self):
        from narracut.learning.rescan import split_point

        db = np.full(150, -20.0)
        self.assertIsNone(split_point(db, 0, 150 * 240))
        db[60:72] = -60
        self.assertTrue(60 * 240 <= split_point(db, 0, 150 * 240) < 72 * 240)
        db[:62] = -60
        self.assertIsNone(split_point(db, 0, 150 * 240))

    def test_ending_must_be_recovered(self):
        from narracut.learning.rescan import duplicated

        a = self.decoded("Y se le escapa un Jimmy.")
        b = self.decoded("Y se le escapa un gemido. Está caliente.")
        self.assertTrue(duplicated(a, b, b["text"]))
        self.assertFalse(duplicated(a, b, "Un comentario diferente."))
        self.assertFalse(
            duplicated(self.decoded("Y se le escapa un grito."), b, b["text"])
        )
        self.assertFalse(duplicated(a, {**b, "unaligned": ["gemido"]}, b["text"]))

    def test_full_repetition_needs_another_rejected_take(self):
        from narracut.learning.rescan import duplicated

        a = self.decoded("Y lo manda al campo de entrenamiento.")
        b = self.decoded("Y los manda al campo de entrenamiento.")
        self.assertFalse(duplicated(a, b, b["text"]))
        self.assertTrue(duplicated(a, b, b["text"], b["text"]))
        self.assertFalse(duplicated(a, b, b["text"], "No sé"))
