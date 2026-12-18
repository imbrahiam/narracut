import unittest

import numpy as np

from narracut.learning.evaluate import selection_metrics
from narracut.learning.omissions import suspicious_intervals
from narracut.learning.retakes import aligned_words
from narracut.learning.verifier import combine, repeated_inside


def utterance(text):
    return {
        "words": [(i * 4800, (i + 1) * 4800, w) for i, w in enumerate(text.split())],
        "text": text,
    }


class VerifierTest(unittest.TestCase):
    def setUp(self):
        self.parts = [
            utterance(t)
            for t in [
                "Había llegado...",
                "Había llegado tarde...",
                "Había llegado tarde ayer.",
            ]
        ]
        self.units = np.array(
            [
                [i, j, a, b]
                for i, part in enumerate(self.parts)
                for j, (a, b, _) in enumerate(part["words"])
            ]
        )
        self.scores = np.array([0.99] * 5 + [0.1] * 4)
        self.next = np.array([2, -1, 5, -1, -1, -1, -1, -1, -1])

    def check(self, other):
        return combine(self.units, self.parts, self.scores, other, 0.95, self.next, {})[
            0
        ]

    def test_replacement_cannot_also_be_discarded(self):
        result = self.check(self.scores)
        self.assertEqual(result["agreement"], {0: 0, 1: 0})
        self.assertEqual(result["protected"], {1: 0})

    def test_disagreement_vetoes_entire_cut(self):
        other = self.scores.copy()
        other[2] = 0.01
        result = self.check(other)
        self.assertEqual(result["agreement"], {0: 0})
        self.assertEqual(result["protected"], {0: 0})

    def test_unique_word_blocks_protected_cut(self):
        self.parts[2] = utterance("Había llegado temprano ayer.")
        self.assertNotIn(1, self.check(self.scores)["protected"])

    def test_invalid_probability(self):
        other = self.scores.copy()
        other[1] = np.nan
        with self.assertRaises(ValueError):
            self.check(other)

    def test_internal_false_start(self):
        self.assertEqual(
            list(repeated_inside(utterance("Pues es el pues es el momento"))),
            [(0, 3, 3)],
        )
        self.assertEqual(
            list(repeated_inside(utterance("Se han muerto cuántos se han muerto"))),
            [(0, 4, 3)],
        )
        self.assertEqual(list(repeated_inside(utterance("Es el momento de salir"))), [])

    def test_omission_cues_on_raw_clock(self):
        part = {
            "a": 0,
            "b": 600,
            "words": [(24000, 30000, "es"), (54000, 102000, "el")],
        }
        self.assertEqual(
            list(suspicious_intervals(part)),
            [
                (0, 24000, "gap"),
                (30000, 54000, "gap"),
                (54000, 102000, "stretched"),
                (102000, 144000, "gap"),
            ],
        )
        self.assertEqual(
            list(suspicious_intervals({"a": 10, "b": 110, "words": []})),
            [(2400, 26400, "unaligned")],
        )

    def test_long_transcript_is_bound_to_raw_audio(self):
        spec = {"frames": 100000, "weights": "w", "source_sha256": "a"}
        transcript = {
            "settings": {
                "language": "es",
                "mode": "verbatim",
                "seconds": 23,
                "files": {"model.safetensors": "w"},
                "source_sha256": "a",
            },
            "frames": 100000,
            "rate": 48000,
            "parts": [{"words": [{"start": 0, "end": 4110, "text": "Había"}]}],
        }
        self.assertEqual(aligned_words(spec, transcript, self.units[:2]), ["habia", ""])
        transcript["settings"]["source_sha256"] = "other"
        with self.assertRaises(ValueError):
            aligned_words(spec, transcript, self.units)

    def test_reject_duplicate_review_entries(self):
        with self.assertRaises(ValueError):
            selection_metrics(self.parts, self.units, self.scores, [1, 1])
