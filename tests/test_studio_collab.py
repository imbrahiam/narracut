import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut.studio import collab
from narracut.studio.engine import Project, duration, kept_between


class CollabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.tmp / "voz.wav"
        sf.write(self.path, np.zeros(48000), 48000)
        self.folder = self.tmp / collab.FOLDER

    def person(self, name):
        p = Project(self.path)
        p.attach(collab.Log(self.folder, name, p.key))
        return p

    def test_two_people_converge_and_see_each_other(self):
        ana, luis = self.person("Ana"), self.person("Luis")
        ana.change(1000, 2000, False)
        got = luis.merge()
        self.assertEqual([c["author"] for c in got], ["Ana"])
        self.assertEqual(luis.spans, [(0, 1000), (2000, 48000)])
        self.assertIn("Cortó", got[0]["label"])
        # Overlapping edits made without seeing each other's: both end up identical.
        ana.change(5000, 6000, False)
        luis.change(5500, 7000, False)
        luis.change(5500, 5800, True)
        ana.merge(), luis.merge()
        self.assertEqual(ana.state(), luis.state())
        self.assertTrue(ana.collab.conflicts())
        self.assertTrue((self.folder / "Ana.jsonl").exists() and (self.folder / "Luis.jsonl").exists())
        self.assertFalse((self.tmp / "voz.wav.studio.json").exists())

    def test_undo_reverts_only_your_own_change_and_redo_brings_it_back(self):
        ana, luis = self.person("Ana"), self.person("Luis")
        ana.change(1000, 2000, False)
        luis.merge()
        luis.change(3000, 4000, False)
        ana.merge()
        luis.history(True)
        ana.merge()
        self.assertEqual(ana.spans, [(0, 1000), (2000, 48000)])
        luis.history(False)
        ana.merge()
        self.assertEqual(ana.spans, [(0, 1000), (2000, 3000), (4000, 48000)])
        self.assertEqual(ana.state(), luis.state())

    def test_going_back_to_a_version_is_itself_undoable(self):
        ana = self.person("Ana")
        ana.change(1000, 2000, False)
        first = ana.collab.ordered()[-1]["id"]
        ana.change(3000, 4000, False)
        ana.change(0, 48000, None, index=None)
        ana.restore(first)
        self.assertEqual(ana.spans, [(0, 1000), (2000, 48000)])
        ana.history(True)
        self.assertEqual(ana.spans, [(0, 1000), (2000, 3000), (4000, 48000)])
        self.assertEqual(len(ana.collab.changes), 4)  # nothing is ever deleted

    def test_existing_edits_open_the_history_and_bad_lines_are_skipped(self):
        p = Project(self.path)
        p.change(100, 200, False)
        p.attach(collab.Log(self.folder, "Ana", p.key))
        self.assertEqual(p.collab.ordered()[0]["label"], "Estado inicial")
        (self.folder / "Otro.jsonl").write_text('{"id": "x", "key": "otra", "ops": []}\n{"id": "y"')
        luis = self.person("Luis")
        self.assertEqual(luis.spans, [(0, 100), (200, 48000)])
        self.assertEqual(luis.collab.skipped, 1)  # the unfinished line waits for its sync

    def test_review_confirmation_and_astra_cuts_travel(self):
        ana, luis = self.person("Ana"), self.person("Luis")
        ana.queue = luis.queue = [(1000, 2000, "duda", "x")]
        ana.cut_many([(1200, 1300)], index=0, machine=True)
        ana.change(1000, 2000, index=0)
        luis.merge()
        self.assertEqual(luis.astra, {"0": [(1200, 1300)]})
        self.assertEqual(luis.checked["0"][2], "Revisado")
        self.assertEqual(collab.load(self.tmp, ana.key, ana.base)["checked"], luis.checked)

    def test_presence_lines_travel_and_expire(self):
        collab.write_presence(self.folder, "María", "key-1", 12345, True, [12000, 13000], device="Mac")
        collab.write_presence(self.folder, "María", "key-1", 40000, False, device="Desktop")
        collab.write_presence(self.folder, "Luis", "key-1", None, False, device="Desktop")
        collab.write_presence(self.folder, "Otra obra", "key-2", 999, True, device="Mac")
        peers = collab.read_presence(
            self.folder, "key-1", exclude="María", exclude_device="Mac"
        )
        # The same person on another device is still visible, device and all.
        self.assertEqual(
            [(p["author"], p["device"], p["pos"]) for p in peers],
            [("María", "Desktop", 40000)],
        )
        everyone = collab.read_presence(self.folder, "key-1", exclude="Ana")
        self.assertEqual([p["device"] for p in everyone], ["Desktop", "Mac"])
        stale = collab.read_presence(
            self.folder, "key-1", exclude="Ana", now=everyone[0]["time"] + 31
        )
        self.assertEqual(stale, [])
        self.assertEqual(
            collab.presence_path(self.folder, "María", "Mac").name, "María.Mac.presence.json"
        )
        # A name is the same person whatever its case: this machine's line stays hidden.
        mine = collab.read_presence(self.folder, "key-1", exclude="maría", exclude_device="Mac")
        self.assertEqual([p["device"] for p in mine], ["Desktop"])

    def test_roster_counts_only_humans_for_the_split(self):
        ana = self.person("Ana")
        ana.change(1000, 2000, False)
        machine = collab.Log(self.folder, "Astra", ana.key)
        machine.append([["keep", 5000, 6000, False]], "Astra cortó")
        luis = self.person("Luis")
        luis.merge()
        self.assertEqual([r["name"] for r in luis.collab.roster()], ["Ana"])
        # The same name in another case is one person, in the roster and in the people list.
        collab.Log(self.folder, "ana", ana.key).append([["keep", 7000, 8000, False]], "otra")
        luis.merge()
        self.assertEqual([r["name"] for r in luis.collab.roster()], ["Ana"])
        self.assertEqual([r["name"] for r in luis.collab.people()].count("Ana"), 1)

    def test_kept_between_matches_the_whole_list_sum(self):
        spans = [(0, 100), (300, 700), (900, 48000)]
        for a, b in [(0, 48000), (50, 350), (100, 300), (699, 901), (48000, 48000), (200, 200)]:
            self.assertEqual(
                kept_between(spans, a, b), duration(spans, b) - duration(spans, a), (a, b)
            )

    def test_names_are_safe_file_names(self):
        self.assertEqual(collab.slug(collab.clean(" María José ")), "María_José")
        with self.assertRaises(ValueError):
            collab.clean("../")


if __name__ == "__main__":
    unittest.main()


class BridgeCollab(unittest.TestCase):
    def test_opening_a_project_never_spends_astras_quota_by_itself(self):
        try:
            from narracut.studio import desktop
        except ModuleNotFoundError as exc:
            if exc.name not in ("PySide6", "sounddevice"):
                raise
            self.skipTest("requires studio extra")
        from unittest.mock import patch

        from narracut.studio import memory, triage
        from narracut.studio.engine import source_revision, verified_digest

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(memory, "HOME", tmp / "memory"))
        self.enterContext(patch.object(triage, "ROOT", tmp / "triage"))
        self.enterContext(patch.object(desktop.astra, "HOME", tmp / "home"))
        root = tmp / "obra"
        (root / "draft").mkdir(parents=True)
        source = tmp / "crudo.wav"
        sf.write(source, np.zeros(48000), 48000)
        sha = verified_digest(source, source_revision(source))
        (root / "draft" / "raw.json").write_text(json.dumps({"source": str(source), "source_sha256": sha, "frames": 48000}))
        (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 48000]]}))
        meta = tmp / "home" / "projects" / (Project(root).key + ".json")
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({"auto": True}))  # the review was on last time
        b = desktop.Bridge(None)
        with patch.object(desktop.Bridge, "start_auto") as start, \
                patch.object(desktop, "Indexer"):
            b.load(root)
        start.assert_not_called()
        self.assertTrue(b.auto)
        self.assertTrue(b.state()["paused"])  # Reanudar análisis starts it, by hand

    def test_enable_merge_and_history_through_the_app(self):
        try:
            from narracut.studio import desktop
        except ModuleNotFoundError as exc:
            if exc.name not in ("PySide6", "sounddevice"):
                raise
            self.skipTest("requires studio extra")
        from unittest.mock import patch

        from narracut.studio import memory, triage
        from narracut.studio.engine import source_revision, verified_digest

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(memory, "HOME", tmp / "memory"))
        self.enterContext(patch.object(triage, "ROOT", tmp / "triage"))
        self.enterContext(patch.object(collab, "NAME", tmp / "autor.json"))
        root = tmp / "obra"
        (root / "draft").mkdir(parents=True)
        source = tmp / "crudo.wav"
        sf.write(source, np.zeros(48000), 48000)
        sha = verified_digest(source, source_revision(source))
        (root / "draft" / "raw.json").write_text(json.dumps({"source": str(source), "source_sha256": sha, "frames": 48000}))
        (root / "draft" / "plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 48000]]}))
        b = desktop.Bridge(None)
        b.p = Project(root)
        b.reviews = []
        b.change(["cut", 100, 200])
        b.collaboration(["enable", "Ana"])
        self.assertEqual(b.state()["collab"]["author"], "Ana")
        self.assertEqual(b.state()["name"], "obra")  # the folder, not the raw's "input"
        with patch.object(desktop.astra, "HOME", tmp / "home"):
            b.remember(root)
            rows = json.loads((tmp / "home" / "library.json").read_text())
        self.assertEqual(rows[0]["name"], "obra")
        luis = Project(root)
        luis.attach(collab.Log(root / collab.FOLDER, "Luis", luis.key))
        self.assertEqual(luis.spans, [(0, 100), (200, 48000)])
        luis.change(1000, 2000, False)
        b.merge_remote()
        self.assertEqual(b.p.spans, [(0, 100), (200, 1000), (2000, 48000)])
        zones = b.state()["collab"]["territories"]
        self.assertEqual([z["author"] for z in zones], ["Ana", "Luis"])
        # Half of the raw audio, fixed in source frames.
        self.assertEqual((zones[0]["a"], zones[0]["b"], zones[0]["mine"]), (0, 24000, True))
        self.assertEqual((zones[1]["a"], zones[1]["b"], zones[1]["mine"]), (24000, 48000, False))
        history = b.collaboration(["history"])
        self.assertEqual([c["author"] for c in history["changes"]], ["Luis", "Ana"])
        b.collaboration(["revert", history["changes"][0]["id"]])
        self.assertEqual(b.p.spans, [(0, 100), (200, 48000)])
        # Editing does not move the raw-audio boundary.
        zones = b.state()["collab"]["territories"]
        self.assertEqual(zones[0]["b"], 24000)
        self.assertTrue(b.state()["undo"] is False)  # Ana has no own edit to undo yet
        # Ana's part marks where she left off: the end of her latest cut.
        b.change(["cut", 3000, 3500])
        zones = b.state()["collab"]["territories"]
        self.assertEqual(zones[0]["last"], 3500)
        self.assertNotIn("last", zones[1])
        # Reopening finds this person's view of the shared folder.
        # The last listening frame is remembered with the project meta.
        b.meta = tmp / "meta.json"
        b.remember_resume(41000, force=True)
        self.assertEqual(json.loads(b.meta.read_text())["resume"], 41000)
        self.assertEqual(b.state()["resume"], 41000)
        # Listening, even far ahead, never moves a boundary.
        zones = b.state()["collab"]["territories"]
        self.assertEqual((zones[0]["a"], zones[0]["b"]), (0, 24000))
        b.remember_resume(100, force=True)
        self.assertEqual(json.loads(b.meta.read_text())["covered"], 41000)
        # An agreed split in the shared folder wins, the same on every machine.
        collab.write_split(root / collab.FOLDER, 8000, ["Ana", "Luis"])
        zones = b.state()["collab"]["territories"]
        self.assertEqual([(z["author"], z["a"], z["b"]) for z in zones],
                         [("Ana", 8000, 28000), ("Luis", 28000, 48000)])
        self.assertEqual([z["mine"] for z in zones], [True, False])
        # The split may spell the name in another case: it is still this person's part.
        collab.write_split(root / collab.FOLDER, 0, ["ana", "Luis"])
        zones = b.state()["collab"]["territories"]
        self.assertEqual([(z["a"], z["mine"]) for z in zones], [(0, True), (24000, False)])
        luis_desktop = collab.Log(root / collab.FOLDER, "Luis Desktop", b.p.key)
        luis_desktop.append([], "otro equipo")
        b.merge_remote()
        self.assertEqual(len(b.state()["collab"]["territories"]), 2)  # no third slice
        self.assertEqual(desktop.own_session(root).name, "Ana.studio.json")
        again = desktop.join(Project(root, session=desktop.own_session(root)))
        self.assertEqual(again.spans, b.p.spans)
