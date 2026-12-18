import unittest

import numpy as np

from narracut.learning import breath_cuts as bc

RATE = 16000


def scene(seed=0, n=40):
    """Alternating words (tones) and gaps: quiet noise (inhale), silence, or a loud sound."""
    rng = np.random.default_rng(seed)
    audio, words, kinds, t = [], [], [], 0
    for i in range(n):
        dur = int(0.4 * RATE)
        word = 0.3 * np.sin(2 * np.pi * 220 * np.arange(dur) / RATE)
        words.append((t, t + dur, "palabra." if i % 2 else "Palabra"))
        audio.append(word)
        t += dur
        kind = ("breath", "silence", "breath", "loud")[i % 4]
        g = int(0.3 * RATE) if kind != "silence" else int(0.08 * RATE)
        if kind == "breath":
            gap = 0.01 * rng.normal(size=g)
        elif kind == "loud":
            gap = 0.6 * np.sin(2 * np.pi * 150 * np.arange(g) / RATE)
        else:
            gap = 0.0005 * rng.normal(size=g)
        audio.append(gap)
        kinds.append(kind)
        t += g
    return np.concatenate(audio).astype(np.float32), words, kinds


class BreathCuts(unittest.TestCase):
    def test_gaps_and_labels_from_a_partial_reference(self):
        audio, words, kinds = scene()
        rows = bc.gaps(words, audio, RATE)
        self.assertEqual(len(rows), len(words) - 1)
        # The editor cut every inhale (leaving 10 ms and 50 ms), kept the rest; the last
        # gap overlaps a content cut and must stay unknown.
        intervals, prev = [], 0
        for r, kind in zip(rows[:-1], kinds):
            if kind == "breath":
                a, b = r["start"] + 160, r["end"] - 800
                intervals += [(prev, a, 0), (a, b, 1)]
                prev = b
        last = rows[-1]
        intervals += [(prev, last["start"] - 2000, 0), (last["start"] - 2000, last["end"], 1)]
        y, cuts = bc.label(rows, intervals, rate=RATE)
        expected = [1 if k == "breath" else 0 for k in kinds[: len(rows)]]
        expected[-1] = -1
        self.assertEqual(y.tolist(), expected)
        self.assertEqual(cuts[0], (rows[0]["start"] + 160, rows[0]["end"] - 800))
        model = bc.fit(rows, y, cuts)
        self.assertAlmostEqual(model["after_word"], 160)
        self.assertAlmostEqual(model["before_word"], 800)
        p = bc.predict(model, rows)
        self.assertTrue(all(p[i] > 0.9 for i, k in enumerate(kinds[: len(rows)]) if k == "breath"))
        self.assertTrue(all(p[i] < 0.5 for i, k in enumerate(kinds[: len(rows)]) if k == "silence"))

    def test_apply_cuts_only_gap_audio_and_lists_loud_sounds(self):
        audio, words, kinds = scene(1)
        rows = bc.gaps(words, audio, RATE)
        y = np.array([1 if k == "breath" else 0 for k in kinds[: len(rows)]])
        cuts = [(r["start"] + 160, r["end"] - 800) if k == "breath" else None for r, k in zip(rows, kinds)]
        model = bc.fit(rows, y, cuts)
        spans = [(0, len(audio))]
        after = rows[4]["start"]
        new, applied, review = bc.apply(model, rows, spans, after=after, shortest=800)
        for a, b, _ in applied:
            self.assertTrue(any(r["start"] <= a and b <= r["end"] for r in rows))
            self.assertGreaterEqual(a, after)
        for w0, w1, _ in words:  # no word loses a sample
            self.assertTrue(any(x <= w0 and w1 <= y for x, y in new))
        breaths = sum(1 for r, k in zip(rows, kinds) if k == "breath" and r["start"] >= after)
        self.assertEqual(len(applied), breaths)
        self.assertTrue(review and all(kind == "sonido" for *_, kind in review))


if __name__ == "__main__":
    unittest.main()
