import io
import unittest

import numpy as np
import soundfile as sf

from narracut.learning.boundaries import (
    corroborated,
    policies,
    posterior,
    review_rows,
    starts,
)
from narracut.learning.diagnostics import paired, suffix_ceiling
from narracut.learning.evaluate import matched_queue
from narracut.learning.prosody import measurements, trace


class WaveformTest(unittest.TestCase):
    def waveform(self, x, rate=48000):
        buf = io.BytesIO()
        sf.write(buf, x, rate, format="WAV")
        buf.seek(0)
        with sf.SoundFile(buf) as f:
            return trace(f)

    def test_phase_inversion_does_not_cancel(self):
        t = np.arange(48000) / 48000
        sine = 0.25 * np.sin(2 * np.pi * 200 * t)
        data = self.waveform(np.column_stack([sine, -sine]))
        self.assertEqual(data.shape, (100, 4))
        np.testing.assert_allclose(data[:, 0], -15.05, atol=0.02)
        np.testing.assert_allclose(data[2:-2, 2], 200, atol=8)

    def test_partial_frame_and_silent_placeholder(self):
        track = self.waveform(np.zeros(1500))
        data = measurements(
            track,
            [
                {"a": 0, "b": 6, "words": []},
                {"a": 6, "b": 7, "words": [(1500, 1500, "")]},
            ],
        )
        self.assertEqual(data.shape, (2, 40))
        self.assertTrue(np.isfinite(data).all())
        self.assertEqual(data[0, 7], 0)

    def test_reject_wrong_rate(self):
        with self.assertRaises(ValueError):
            self.waveform(np.zeros(4800), 44100)


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.units = np.array(
            [[0, 0, 0, 4800], [0, 1, 4800, 9600], [1, 0, 24000, 28800]]
        )
        self.parts = [
            {
                "a": 0,
                "b": 40,
                "words": [[0, 4800, "uno"], [4800, 9600, "dos"]],
                "text": "uno dos",
            },
            {"a": 100, "b": 120, "words": [], "text": ""},
        ]
        self.p = np.array([0.01, 0.999, 0.999])
        self.previous = {
            key: self.p.copy() for key in ("multimodal", "verifier", "timing_text")
        }

    def test_only_a_single_clean_transition_is_a_target(self):
        for truth, target in [
            ([1, 1, 0], [1, 0, 0]),
            ([0, 1, 1], [0, 1, 1]),
            ([1, 0, 0], [-1, -1, 0]),
            ([0, -1, 1], [-1, -1, 1]),
        ]:
            np.testing.assert_array_equal(starts(self.units, np.array(truth)), target)

    def test_a_lost_replacement_cannot_justify_a_cut(self):
        def phrase(a, text):
            return {
                "a": a,
                "b": a + 50,
                "words": [[0, 1, w] for w in text.split()],
                "text": text,
            }

        parts = [
            phrase(0, "toma de prueba"),
            phrase(100, "toma de prueba adicional"),
            phrase(200, "prueba adicional final"),
        ]
        self.assertEqual(corroborated(parts, {0: 0}), {0: 0})
        self.assertEqual(corroborated(parts, {0: 0, 1: 2}), {1: 2})
        parts[1]["a"] = 5000
        self.assertFalse(corroborated(parts, {0: 0}))

    def test_equal_review_budget_keeps_original_alerts(self):
        self.assertEqual(matched_queue(self.units, [1], 2, self.p), [1, 0])
        with self.assertRaises(ValueError):
            matched_queue(self.units, [1, 1], 2, self.p)

    def test_competing_boundaries_reset_for_next_take(self):
        np.testing.assert_allclose(
            posterior(self.units, np.zeros(3)), [1 / 3, 2 / 3, 1 / 2]
        )

    def policy(self):
        return policies(self.units, self.parts, self.previous, self.p, 0.97)[0]

    def test_only_aligned_and_agreed_cuts(self):
        self.assertEqual(self.policy()["boundary-precise"], {0: 1})
        self.previous["verifier"][0] = 0.99
        self.assertEqual(self.policy()["boundary-agreement"], {})

    def test_internal_repetition_abstains(self):
        self.parts[0]["words"][1][2] = "uno"
        self.assertEqual(self.policy()["boundary-precise"], {})

    def test_weak_left_edge_abstains(self):
        for scores in [*self.previous.values(), self.p]:
            scores[0] = 0.4
        self.assertEqual(self.policy()["boundary-precise"], {})

    def test_prior_queue_survives_and_new_alert_is_labelled(self):
        p = np.array([0.0, 0.0, 0.03])
        rows = list(
            review_rows(
                self.parts, self.units, self.previous, {}, p, p, {0: {"unit": 0}}
            )
        )
        self.assertEqual(
            [(r["unit"], r["new_alert"]) for r in rows], [(0, False), (1, True)]
        )

    def test_non_suffix_ceiling_resets_across_utterances(self):
        result = suffix_ceiling(self.units, np.array([1, 0, 1]))
        self.assertEqual(result["affected_utterances"], 1)
        self.assertEqual(
            suffix_ceiling(self.units, np.array([1, 0, 1]), {0})["flagged_tokens"], 1
        )
        self.assertEqual(result["max_recall_without_known_false_drops"], 0.5)
        result = suffix_ceiling(self.units, np.array([1, -1, 0]))
        self.assertEqual(result["discardable_before_last_kept"], 0)

    def test_paired_resampling(self):
        self.units[2, 2:] += 300 * 48000
        selected = np.array([False, True, True])
        y = np.array([0, 1, 1])
        result = paired(self.units, y, selected, selected, 310 * 48000)
        self.assertEqual(result["precision_delta_pp"], [0.0, 0.0])
        self.assertEqual(result["recall_delta_pp"], [0.0, 0.0])
        self.assertIsNone(
            paired(self.units, y, selected, ~selected, 310 * 48000)[
                "precision_delta_pp"
            ]
        )
