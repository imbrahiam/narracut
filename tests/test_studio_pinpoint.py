import unittest

from narracut.studio.pinpoint import locate, requests

R = 1000
WORDS = [(0, 200, "hermano"), (250, 400, "menor."), (600, 700, "Y"), (700, 780, "le"), (780, 900, "sugi..."),
         (1300, 1400, "y"), (1400, 1480, "le"), (1480, 1800, "preguntó"), (1900, 2100, "mal"), (2400, 2600, "es")]


class Pinpoint(unittest.TestCase):
    def test_requests_keep_only_the_fragments_to_cut(self):
        self.assertEqual(
            requests("Cortar «y le sugi…» y empalmar «hermano menor» con «y le preguntó»."),
            [("fragment", ["y", "le", "sugi"], None)],
        )
        self.assertEqual(
            requests("Cortar el primer «amba» y la inhalación antes de «inspiraran», conservando «miedo»."),
            [("fragment", ["amba"], None)],
        )
        self.assertEqual(requests("Cortar la inhalación entre «mal» y «es un alivio»."),
                         [("gap", ["mal"], ["es", "un", "alivio"])])
        self.assertEqual(requests("Mantener los empalmes."), [])

    def test_a_false_start_runs_to_the_restart(self):
        cut = locate(("fragment", ["y", "le", "sugi"], None), WORDS, R)
        self.assertEqual(cut, (600, 1300 - 30))
        # Without a restart right after it, a quote is not treated as a false start.
        self.assertIsNone(locate(("fragment", ["hermano"], None), WORDS, R))

    def test_a_gap_uses_the_breath_margins(self):
        self.assertEqual(locate(("gap", ["mal"], ["es"]), WORDS, R), (2100 + 11, 2400 - 49))


if __name__ == "__main__":
    unittest.main()
