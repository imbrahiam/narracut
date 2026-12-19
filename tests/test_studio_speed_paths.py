import random
import unittest

from narracut.studio.engine import modify


def reference(spans, a, b, keep):
    """The original linear version, kept as the definition of modify()."""
    result = []
    if keep:
        for x, y in sorted([*spans, (a, b)]):
            if result and x <= result[-1][1]:
                result[-1] = (result[-1][0], max(y, result[-1][1]))
            else:
                result.append((x, y))
    else:
        for x, y in spans:
            if x < a:
                result.append((x, min(y, a)))
            if y > b:
                result.append((max(x, b), y))
    return result


class FastPathsMatchTheDefinitions(unittest.TestCase):
    def test_modify_matches_the_linear_definition(self):
        rng = random.Random(7)
        for _ in range(3000):
            spans = [(0, 1000)]
            for _ in range(rng.randrange(1, 12)):
                a = rng.randrange(0, 999)
                b = rng.randrange(a + 1, 1001)
                keep = rng.random() < 0.4
                expected = reference(spans, a, b, keep)
                spans = modify(spans, a, b, keep)
                self.assertEqual(spans, expected)

    def test_window_words_matches_a_full_scan(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from narracut.studio import triage

        rng = random.Random(3)
        listed, t = [], 0
        for _ in range(400):
            t += rng.randrange(1, 40)
            listed.append((t, t + rng.randrange(1, 60), "w"))
        with patch.object(triage, "words", return_value=listed):
            for _ in range(500):
                l = rng.randrange(0, t)
                r = l + rng.randrange(0, 300)
                full = [w for w in listed if l <= w[0] and w[1] <= r]
                self.assertEqual(triage.window_words(SimpleNamespace(), l, r), full)


if __name__ == "__main__":
    unittest.main()
