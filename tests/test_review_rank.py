import unittest

import numpy as np

from narracut.learning.review_rank import context, prioritize, report, suggestions


class ReviewRankTests(unittest.TestCase):
    def test_excludes_dropped_words_from_scores_and_hits(self):
        units = np.array(
            [[0, 0, 0, 10], [0, 1, 10, 20], [1, 0, 20, 30], [2, 0, 30, 40]]
        )
        scores = np.array([0.2, 0.9, 0.7, 0.3])
        rows = suggestions(
            units,
            np.array([True, False, False, True]),
            scores,
            scores,
            np.array([-1, 1, 1, 1]),
        )
        self.assertEqual(rows, [(0, 0, 10, 0.2, 0.2, 0), (2, 30, 40, 0.3, 0.3, 1)])

    def test_reserves_fifty_and_counts_words_separately(self):
        rows = [(i, 0, 48000, 1 - i / 100, 0, 0) for i in range(51)]
        extra = (51, 0, 96000, 0.1, 1, 3)
        ranked = prioritize([extra, *reversed(rows)])
        self.assertEqual(ranked, rows[:50] + [extra, rows[50]])
        self.assertEqual(
            report(ranked, 51),
            {"listened": 51, "hits": 1, "cut_units": 3, "seconds": 52},
        )

    def test_context_never_wraps_the_recording(self):
        x = np.ones((6, 76))
        x[-1] = 9
        got = context(x)
        self.assertEqual(got.shape, (6, 220))
        self.assertEqual(got[0].max(), 1)
        self.assertEqual(np.count_nonzero(got[-1, 76:148]), 0)
