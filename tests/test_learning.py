import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.audio.raw_edit import validate_choices
from narracut.learning.encode import tokens
from narracut.learning.evaluate import union, workload
from narracut.learning.features import repetition, shifted
from narracut.learning.feedback import collect, queue, supervised
from narracut.learning.policy import decide, labels, metrics, threshold_for
from narracut.review.listen import save


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.units = np.array(
            [
                [0, 0, 0, 20],
                [0, 1, 20, 40],
                [0, 2, 40, 60],
                [1, 0, 60, 80],
                [2, 0, 80, 80],
            ]
        )

    def test_mixed_and_zero_length_are_unknown(self):
        result = labels(self.units, [(2, 30), (60, 80)])
        np.testing.assert_array_equal(result, [0, -1, 1, 0, -1])
        with self.assertRaises(ValueError):
            labels(self.units, [(0, 50), (30, 60)])

    def test_coverage_has_no_duplicates(self):
        self.assertEqual(
            union([(12, 30), (0, 12), (4, 8), (45, 50)]), [(0, 30), (45, 50)]
        )
        with self.assertRaises(ValueError):
            union([(50, 50)])

    def test_abstain_before_a_gap(self):
        decisions, mask = decide(self.units, np.array([1, 0.2, 0.9, 0.6, 0.1]), 0.7)
        self.assertEqual(decisions, {0: 2})
        np.testing.assert_array_equal(mask, [0, 0, 1, 0, 0])
        with self.assertRaises(ValueError):
            decide(self.units, np.full(5, np.nan), 0.7)

    def test_count_errors_by_event_and_token(self):
        mask = decide(self.units, np.ones(5), 0.5)[1]
        m = metrics(self.units, np.array([0, 0, 1, -1, 1]), mask)
        self.assertEqual(
            (
                m["wrongly_dropped"],
                m["cuts_touching_kept"],
                m["cuts_touching_uncertain"],
            ),
            (2, 1, 1),
        )
        self.assertEqual((m["precision"], m["recall"]), (0.5, 1))

    def test_too_few_calibration_examples(self):
        scores = np.ones(len(self.units))
        threshold = threshold_for(self.units, scores, scores)
        self.assertFalse(decide(self.units, scores, threshold)[0])

    def test_repetition_direction_and_padding(self):
        np.testing.assert_array_equal(shifted(np.array([1, 2]), -3), [0, 0])
        ids = np.array([1, 4, 1, 1])
        result = repetition(
            ids, np.array([0, 1000, 2000, 30 * 48000]), np.ones((4, 2, 1))
        )
        self.assertEqual(result[0, 2], 0)
        self.assertGreater(result[0, 8], 0)
        self.assertGreater(result[2, 2], 0)
        self.assertEqual(result[3, 2], 0)

    def test_workload_includes_untranscribed_takes(self):
        p = [
            {"a": 0, "b": 100, "words": [1]},
            {"a": 200, "b": 300, "words": []},
            {"a": 400, "b": 500, "words": [2]},
        ]
        policies = {"rules": {}, "multimodal-draft": {0: 1}, "consensus": {}}
        w = workload(p, self.units, np.ones(5), np.zeros(5), policies)
        self.assertEqual(
            (
                w["flagged_utterances"],
                w["missed_utterances"],
                w["flagged_seconds_without_context"],
            ),
            (2, 1, 1),
        )


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.path = folder / "review.csv"
        self.output = folder / "reviewed.json"
        utterances = folder / "utterances.json"
        self.args = (folder, utterances, folder, self.path)
        self.parts = [
            {
                "a": 1,
                "b": 5,
                "text": "hola hola",
                "words": [[240, 480, "hola"], [480, 1200, "hola"]],
            },
            {"a": 10, "b": 20, "text": "", "words": []},
            {"a": 30, "b": 40, "text": "fin", "words": [[7200, 9600, "fin"]]},
        ]
        self.units = np.array(
            [
                [0, 0, 240, 480],
                [0, 1, 480, 1200],
                [1, 0, 2400, 4800],
                [2, 0, 7200, 9600],
            ]
        )
        save(utterances, {"source_sha256": "raw", "parts": self.parts})
        self.meta = {"source": "raw", "utterances": digest(utterances)}
        save(folder / "encoder.json", self.meta)
        np.savez(folder / "features.npz", units=self.units)
        save(
            folder / "features.json",
            {
                "encoder": digest(folder / "encoder.json"),
                "data": digest(folder / "features.npz"),
            },
        )
        np.savez(folder / "scores.npz", multimodal=np.ones(4), timing_text=np.ones(4))
        save(
            folder / "frozen.json",
            {
                "source": "raw",
                "features": digest(folder / "features.json"),
                "scores": digest(folder / "scores.npz"),
            },
        )
        queue(*self.args)
        with self.path.open() as f:
            self.rows = sorted(csv.DictReader(f), key=lambda row: int(row["unit"]))

    def write(self):
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.rows[0].keys())
            w.writeheader()
            w.writerows(self.rows)

    def test_blank_rows_never_become_training_labels(self):
        self.assertEqual(list(tokens(self.parts))[2], (1, 2400, 4800, ""))
        self.rows[0]["decision"] = "1"
        self.rows[1]["decision"] = "drop"
        self.write()
        collect(*self.args, self.output)
        doc = json.loads(self.output.read_text())
        validate_choices(self.parts, doc, 9600)
        self.assertEqual(doc["overrides"], {"0": 1, "1": 0})
        np.testing.assert_array_equal(
            supervised(self.output, self.meta, self.units), [0, 1, 1, -1]
        )
        with self.assertRaises(ValueError):
            supervised(self.output, {**self.meta, "source": "different"}, self.units)

    def test_reject_stale_or_misaligned_row(self):
        self.rows[0]["decision"] = "keep"
        for key in [
            "source_sha256",
            "utterances_sha256",
            "start_s",
            "word_count",
            "unit",
        ]:
            previous = self.rows[0][key]
            self.rows[0][key] = "1" if key == "unit" else "99"
            self.write()
            with self.subTest(key=key), self.assertRaises(ValueError):
                collect(*self.args, self.output)
            self.rows[0][key] = previous

    def test_bad_decisions_and_empty_sheet(self):
        for d in ["", "0", "2", "yes"]:
            self.rows[0]["decision"] = d
            self.write()
            with self.subTest(d=d), self.assertRaises(ValueError):
                collect(*self.args, self.output)

    def test_explicit_keep(self):
        self.rows[0]["decision"] = "keep"
        self.write()
        collect(*self.args, self.output)
        np.testing.assert_array_equal(
            supervised(self.output, self.meta, self.units), [0, 0, -1, -1]
        )
