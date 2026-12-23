import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut.learning.adjudicate import (
    flip,
    order,
    quote_support,
    verdict,
)
from narracut.learning.partial_reference import (
    CUT,
    KEEP,
    UNKNOWN,
    build,
    locate,
    refine,
    resolve,
    split,
    unit_labels,
)
from narracut.learning.policy import with_human_labels


def noise(n, seed):
    # Band-limited so that a 3x hold and decimation round trip keeps the waveform.
    x = np.random.default_rng(seed).normal(0, 0.2, n + 15)
    return np.convolve(x, np.hanning(16) / 8, mode="valid")[:n].astype(np.float32)


class PartialReference(unittest.TestCase):
    def test_split_finds_single_cut(self):
        raw = noise(6000, 1)
        reference = np.r_[raw[:1000], raw[1500:3500]]
        k, r = split(reference, raw[:3000], raw[500:3500])
        self.assertEqual(k, 1000)
        self.assertGreater(r, 0.999)

    def test_overlap_of_keep_and_cut_is_unknown(self):
        merged = resolve([(0, 100, KEEP, "m"), (80, 150, CUT, "c"), (150, 200, KEEP, "m")])
        self.assertEqual(merged, [(0, 80, KEEP), (80, 100, UNKNOWN), (100, 150, CUT), (150, 200, KEEP)])

    def test_unit_labels_leave_gaps_unknown(self):
        units = np.array([[0, 0, 0, 300], [0, 1, 300, 600], [1, 0, 900, 1200]])
        got = unit_labels(units, [(0, 100, KEEP), (100, 200, CUT)], 3)
        self.assertEqual(got.tolist(), [KEEP, CUT, UNKNOWN])

    def test_build_only_labels_explained_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rate, window = 1000, 500
            raw = noise(12000, 3)
            # Edited: [0, 2000) kept, [2000, 2600) cut, then [2600, 5100) kept.
            # Two cuts inside one span stay unexplained, so that stretch is unknown.
            ref = np.r_[raw[:2000], raw[2600:5100], raw[5600:6200], raw[7000:8000]]
            sf.write(tmp / "ref.flac", ref, rate, subtype="PCM_24")
            sf.write(tmp / "raw.wav", np.repeat(raw, 3), rate * 3, subtype="FLOAT")
            matches = [[0, 0, 1.0], [500, 500, 1.0], [1000, 1000, 1.0], [1500, 1500, 1.0],
                       [2000, 2600, 1.0], [2500, 3100, 1.0], [5100, 7000, 1.0]]
            (tmp / "align.json").write_text(json.dumps(
                {"rate": rate, "frames_per_window": window, "matches": matches}))
            units = np.array([
                [0, 0, 300, 900],       # kept
                [0, 1, 6300, 7500],     # inside the confirmed cut
                [1, 0, 16200, 16800],   # between the two cuts of an unexplained span
            ])
            np.savez(tmp / "f.npz", units=units, x=np.zeros((3, 1)))
            out = build(tmp / "align.json", tmp / "ref.flac", tmp / "raw.wav",
                        tmp / "f.npz", tmp / "labels.json", max_span=5.0)
            got = np.load(tmp / "labels.npy").tolist()
            self.assertEqual(got, [KEEP, CUT, UNKNOWN])
            self.assertEqual(out["kinds"]["single_cut"], 1)

    def test_locate_needs_a_unique_peak(self):
        y = noise(4000, 5)
        k, value, runner = locate(y[1200:1400], y)
        self.assertEqual(k, 1200)
        self.assertGreater(value, 0.999)
        self.assertLess(runner, 0.9)
        k, value, runner = locate(y[1200:1400], np.r_[y, y])
        self.assertGreater(runner, 0.999)  # two identical copies: ambiguous

    def test_refine_explains_two_cuts_in_one_span(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = noise(6000, 7)
            # One window pair spans two cuts: [1000, 1300) and [1700, 2000).
            ref = np.r_[raw[:1000], raw[1300:1700], raw[2000:4000]]
            sf.write(tmp / "ref.wav", ref, 1000, subtype="FLOAT")
            sf.write(tmp / "raw.wav", raw, 1000, subtype="FLOAT")
            with sf.SoundFile(tmp / "ref.wav") as r, sf.SoundFile(tmp / "raw.wav") as w:
                got = refine(r, w, 500, 500, 1500, 2100, 500, 1, 0.95, 20, 100)
            cuts = [(a, b) for a, b, label, _ in got if label == CUT]
            self.assertEqual(len(cuts), 2)
            self.assertTrue(1000 <= cuts[0][0] and cuts[0][1] <= 1300)
            self.assertTrue(1700 <= cuts[1][0] and cuts[1][1] <= 2000)
            kept = [(a, b) for a, b, label, _ in got if label == KEEP]
            for a, b in kept:  # no keep inside a cut
                self.assertFalse(a < 1300 and b > 1000 or a < 2000 and b > 1700)

    def test_build_refine_and_units_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rate, window = 1000, 500
            raw = noise(12000, 3)
            ref = np.r_[raw[:2000], raw[2600:5100], raw[5600:6200], raw[7000:8000]]
            sf.write(tmp / "ref.flac", ref, rate, subtype="PCM_24")
            # Same-rate source; units are still at 3x.
            sf.write(tmp / "raw.wav", raw, rate, subtype="FLOAT")
            matches = [[0, 0, 1.0], [500, 500, 1.0], [1000, 1000, 1.0], [1500, 1500, 1.0],
                       [2000, 2600, 1.0], [2500, 3100, 1.0], [5100, 7000, 1.0]]
            (tmp / "align.json").write_text(json.dumps(
                {"rate": rate, "frames_per_window": window, "matches": matches}))
            units = np.array([[0, 0, 300, 900], [0, 1, 6300, 7500],
                              [1, 0, 15750, 16350], [1, 1, 17100, 17700]])
            np.savez(tmp / "f.npz", units=units, x=np.zeros((4, 1)))
            out = build(tmp / "align.json", tmp / "ref.flac", tmp / "raw.wav", tmp / "f.npz",
                        tmp / "labels.json", units_rate=3000)
            self.assertEqual(np.load(tmp / "labels.npy").tolist(), [KEEP, CUT, UNKNOWN, UNKNOWN])
            (tmp / "labels.json").unlink()
            out = build(tmp / "align.json", tmp / "ref.flac", tmp / "raw.wav", tmp / "f.npz",
                        tmp / "labels.json", units_rate=3000, step=400)
            got = np.load(tmp / "labels.npy").tolist()
            # The span with two cuts is now explained: 5300-5400 cut, 5750-5850 kept.
            self.assertEqual(got, [KEEP, CUT, CUT, KEEP])
            self.assertGreaterEqual(out["kinds"]["refined_single_cut"], 1)

    def test_human_labels_override_only_known_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h.npy"
            np.save(path, np.array([-1, 1, 0, -1]))
            y, info = with_human_labels(np.array([0, 0, 1, 1]), path)
            self.assertEqual(y.tolist(), [0, 1, 0, 1])
            self.assertEqual((info["known"], info["to_cut"], info["to_keep"]), (2, 1, 1))
            np.save(path, np.array([0, 1]))
            with self.assertRaises(ValueError):
                with_human_labels(np.array([0, 0, 1]), path)


class PairedAdjudication(unittest.TestCase):
    def test_flip_cut_and_keep(self):
        cut, keep = flip({"overrides": {"3": 0, "5": 2}}, 5, 1)
        self.assertEqual(cut, {3: 0, 5: 1})
        self.assertEqual(keep, {3: 0})

    def test_order_is_deterministic(self):
        self.assertEqual(order("abc"), order("abc"))
        self.assertEqual({order(str(i)) for i in range(20)}, {True, False})

    def test_verdict_maps_choice_through_presentation_order(self):
        reply = {"preferida": 1, "certeza": "alta", "oido": "es un, es un", "motivo": "reinicio", "problema": "repeticion"}
        self.assertEqual(verdict(reply, True, ["es", "un"])["decision"], "cut")
        self.assertEqual(verdict(reply, False, ["es", "un"])["decision"], "keep")
        self.assertEqual(verdict({**reply, "preferida": "igual"}, True, [])["decision"], "same")

    def test_verdict_rejects_missing_audio_and_flags_unsupported_quotes(self):
        with self.assertRaises(ValueError):
            verdict({"error": "sin audio"}, True, [])
        reply = {"preferida": 2, "certeza": "media", "oido": "dragón azul", "motivo": "x"}
        self.assertEqual(verdict(reply, True, ["la", "puerta"])["quote_support"], 0)
        self.assertEqual(quote_support("«La puerta…»", ["la", "Puerta."]), 1)


class HumanCorrections(unittest.TestCase):
    def test_only_touched_or_confirmed_units_get_labels(self):
        from narracut.learning.corrections import collect

        base = [(0, 1000), (2000, 3000)]
        spans = [(0, 1000), (1500, 3000), (5000, 6000)]  # restore 1500-2000, add 5000-6000
        units = np.array([[0, 0, 100, 300], [1, 0, 1600, 1900], [2, 0, 2200, 2800],
                          [3, 0, 5100, 5900], [4, 0, 7000, 7400]])
        got, corrections = collect(base, spans, {"0": [7000, 7400, "Cortar"]}, units)
        self.assertEqual(got.tolist(), [-1, 0, -1, 0, 1])
        self.assertEqual([c["kind"] for c in corrections], ["start_earlier", "restore", "confirm"])

    def test_items_closed_in_bulk_are_not_labels(self):
        from narracut.learning.corrections import DISMISSED, collect

        base = [(0, 1000)]
        units = np.array([[0, 0, 100, 300]])
        got, corrections = collect(base, list(base), {"0": [100, 300, DISMISSED]}, units)
        self.assertEqual((got.tolist(), corrections), ([-1], []))

    def test_run_reads_a_named_session(self):
        from narracut.learning.corrections import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "obra"
            (root / "draft").mkdir(parents=True)
            (root / "draft" / "plan.json").write_text(json.dumps(
                {"source_sha256": "x", "spans": [[0, 1000]]}))
            (root / "studio.json").write_text(json.dumps(
                {"origin": str(root), "spans": [[0, 1000]], "checked": {}}))
            session = Path(tmp) / "copia.ncut"
            session.write_text(json.dumps(
                {"origin": str(root), "spans": [[0, 1000], [2000, 3000]], "checked": {}}))
            np.savez(Path(tmp) / "f.npz", units=np.array([[0, 0, 2200, 2800]]))
            got = run(session, Path(tmp) / "f.npz", Path(tmp) / "c.json")
            self.assertEqual(got["counts"]["keep"], 1)

    def test_machine_cuts_are_not_human_edits(self):
        from narracut.learning.corrections import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "obra"
            (root / "draft").mkdir(parents=True)
            (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": "x", "spans": [[0, 3000]]}))
            (root / "studio.json").write_text(json.dumps(
                {"origin": str(root), "spans": [[0, 1000], [1200, 2500]], "checked": {}}))
            (root / "automatico.json").write_text(json.dumps({"cuts": [[1000, 1200]]}))
            np.savez(Path(tmp) / "f.npz", units=np.array([[0, 0, 2600, 2900]]))
            got = run(root, Path(tmp) / "f.npz", Path(tmp) / "c.json")
            self.assertEqual([c["kind"] for c in got["corrections"]], ["end_earlier"])

    def test_astra_cuts_are_not_human_edits(self):
        from narracut.learning.corrections import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "obra"
            (root / "draft").mkdir(parents=True)
            (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": "x", "spans": [[0, 3000]]}))
            (root / "studio.json").write_text(json.dumps(
                {"origin": str(root), "spans": [[0, 1000], [1200, 3000]], "checked": {},
                 "astra": {"0": [[1000, 1200]]}}))
            np.savez(Path(tmp) / "f.npz", units=np.array([[0, 0, 1000, 1200]]))
            got = run(root, Path(tmp) / "f.npz", Path(tmp) / "c.json")
            self.assertEqual(got["corrections"], [])

    def test_undo_back_to_base_leaves_no_labels(self):
        from narracut.learning.corrections import collect

        base = [(0, 1000)]
        got, corrections = collect(base, list(base), {}, np.array([[0, 0, 100, 900]]))
        self.assertEqual((got.tolist(), corrections), ([-1], []))


class Cascade(unittest.TestCase):
    def test_local_cascade_keeps_draft_and_queues_every_uncertain_case(self):
        from narracut.learning.cascade import resolve

        parts = [{"text": "así", "words": [[0, 480, "así"]]} for _ in range(2)]
        draft = {"mode": "explicit", "overrides": {"0": 0}}
        uncertain = {0: (0, 0.85, 0), 1: (0, 0.4, None)}
        result, queue, resolved = resolve(draft, uncertain, {}, parts, 48000)
        self.assertEqual(result, draft)
        self.assertEqual(resolved, {0: "human", 1: "human"})
        self.assertEqual([row["recommendation"] for row in queue], ["escuchar"] * 2)

    def test_listening_resolves_only_confident_and_backed_cases(self):
        from narracut.learning.cascade import resolve

        parts = [{"a": 0, "b": 10, "text": "a b", "words": [[0, 480, "a"], [480, 960, "b"]]}
                 for _ in range(4)]
        decisions = {"mode": "explicit", "overrides": {"0": 1, "1": 1}, "edges": {}, "internal": []}
        uncertain = {0: (1, 0.6, None), 1: (1, 0.95, 1), 2: (0, 0.95, 0), 3: (0, 0.95, 0)}
        base = {"certainty": "alta", "quote_support": 1.0, "window": [0, 960]}
        verdicts = {
            (0, 1): {**base, "decision": "keep"},
            (1, 1): {**base, "decision": "cut", "certainty": "media"},
            (2, 0): {**base, "decision": "cut"},
            (3, 0): {**base, "decision": "cut", "quote_support": 0.0},
        }
        result, human, resolved = resolve(decisions, uncertain, verdicts, parts, 48000)
        self.assertEqual(result["overrides"], {"1": 1, "2": 0})
        self.assertEqual(resolved, {0: "keep", 1: "human", 2: "cut", 3: "human"})
        self.assertEqual([h["unit"] for h in human], [1, 3])
        self.assertEqual(human[0]["recommendation"], "cortar")

    def test_conservative_extent_needs_its_own_listening(self):
        from narracut.learning.cascade import requests, resolve

        parts = [{"a": 0, "b": 10, "text": "a b c", "words": [[0, 480, "a"], [480, 960, "b"], [960, 1440, "c"]]}]
        decisions = {"mode": "explicit", "overrides": {}, "edges": {}, "internal": []}
        uncertain = {0: (0, 0.95, 2)}
        heard = {"decision": "cut", "certainty": "alta", "quote_support": 1.0, "window": [0, 1440]}
        self.assertEqual(requests(uncertain, {(0, 0): heard}), [(0, 2)])
        result, human, _ = resolve(decisions, uncertain, {(0, 0): heard}, parts, 48000)
        self.assertEqual((result["overrides"], len(human)), ({}, 1))
        result, human, _ = resolve(decisions, uncertain, {(0, 0): heard, (0, 2): heard}, parts, 48000)
        self.assertEqual((result["overrides"], human), ({"0": 2}, []))


class Taxonomy(unittest.TestCase):
    def test_restart_choice_and_missed_aside(self):
        from narracut.learning.taxonomy import breakdown

        words = ["es", "un", "es", "un", "idiota", "carajo", "este", "capitulo", "es", "largo"]
        parts = [{"words": [[i * 9600, (i + 1) * 9600, w] for i, w in enumerate(words[:5])]},
                 {"words": [[(i + 20) * 9600, (i + 21) * 9600, w] for i, w in enumerate(words[5:])]}]
        units = np.array([[0, j, j * 9600, (j + 1) * 9600] for j in range(5)]
                         + [[1, j, (j + 20) * 9600, (j + 21) * 9600] for j in range(5)])
        # The edit drops the second "es un"; the reference drops the first. Nobody
        # removes the aside, which the reference drops.
        actual = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        truth = np.array([1, 1, 0, 0, 0, 1, 1, 1, 1, 1])
        r = breakdown(units, parts, actual, truth)
        self.assertEqual(list(r["false_removal"]["by_kind"]), ["repeated_short_word_choice"])
        self.assertEqual(r["missed"]["by_kind"]["aside_or_unmatched_sentence"]["units"], 5)


if __name__ == "__main__":
    unittest.main()
