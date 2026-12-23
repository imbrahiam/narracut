import json
import urllib.error
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from narracut.studio import relay, sync


class SyncThroughRelay(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(relay, "DATA", tmp / "relay"))
        self.enterContext(patch.object(relay.Handler, "log_message", lambda *_: None))
        self.token = relay.create()
        server = ThreadingHTTPServer(("127.0.0.1", 0), relay.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        self.host, self.guest = tmp / "mac", tmp / "pc"
        for root in (self.host, self.guest):
            (root / "colaboracion").mkdir(parents=True)
        (self.host / "pendientes.csv").write_bytes(b"unidad,riesgo\n1,cascada\n")
        (self.host / "colaboracion" / "brahiam.jsonl").write_text('{"seq":1}\n')
        (self.host / "colaboracion" / "brahiam.Mac.presence.json").write_text('{"pos":1}')
        (self.host / "colaboracion" / "brahiam.studio.json").write_text("{}")  # a local view
        self.config = {"url": self.url, "token": self.token, "host": True}

    def test_guest_joins_and_both_logs_travel(self):
        sync.step(self.host, self.config, device="Mac")
        moved = sync.join(self.guest, f"{self.url}#{self.token}")
        self.assertIn("pendientes.csv", moved["changed"])
        self.assertEqual((self.guest / "colaboracion" / "brahiam.jsonl").read_text(), '{"seq":1}\n')
        self.assertTrue((self.guest / "colaboracion" / "brahiam.Mac.presence.json").exists())
        self.assertFalse((self.guest / "colaboracion" / "brahiam.studio.json").exists())
        self.assertFalse(sync.read_config(self.guest)["host"])
        # The guest's own log and line go up; the host's log grows and comes down.
        (self.guest / "colaboracion" / "Mark.jsonl").write_text('{"seq":1}\n')
        (self.guest / "colaboracion" / "Mark.PC.presence.json").write_text('{"pos":9}')
        sync.step(self.guest, sync.read_config(self.guest), device="PC")
        with (self.host / "colaboracion" / "brahiam.jsonl").open("a") as f:
            f.write('{"seq":2}\n')
        sync.step(self.host, self.config, device="Mac")
        self.assertEqual((self.host / "colaboracion" / "Mark.jsonl").read_text(), '{"seq":1}\n')
        self.assertEqual((self.host / "colaboracion" / "Mark.PC.presence.json").read_text(), '{"pos":9}')
        moved = sync.step(self.guest, sync.read_config(self.guest), device="PC")
        self.assertEqual(moved["down"], ["colaboracion/brahiam.jsonl"])
        self.assertEqual(moved["changed"], [])
        self.assertTrue((self.guest / "colaboracion" / "brahiam.jsonl").read_text().endswith('{"seq":2}\n'))

    def test_growing_files_send_only_what_was_added(self):
        heard = self.host / "colaboracion" / "Astra.escuchas"
        heard.write_bytes(b'{"file":"1"}\n')
        sync.step(self.host, self.config, device="Mac")
        sent = []
        relay_ = sync.Relay(self.url, self.token)
        original = relay_.append
        relay_.append = lambda name, at, tail: (sent.append((name, at, tail)), original(name, at, tail))
        with heard.open("ab") as f:
            f.write(b'{"file":"2"}\n')
        sync.step(self.host, self.config, relay=relay_, device="Mac")
        self.assertEqual(sent, [("colaboracion/Astra.escuchas", 13, b'{"file":"2"}\n')])
        self.assertEqual(relay_.get("colaboracion/Astra.escuchas"), heard.read_bytes())
        with self.assertRaises(sync.SyncError) as caught:  # a stale offset is refused
            relay_.append("colaboracion/Astra.escuchas", 13, b"x\n")
        self.assertEqual(caught.exception.code, 409)

    def test_raw_travels_without_its_path_and_training_snapshots_are_gathered(self):
        (self.host / "draft").mkdir()
        raw = {"source": "/Users/brahiam/obra/extraido/input.wav", "source_sha256": "abc", "frames": 10}
        (self.host / "draft" / "raw.json").write_text(json.dumps(raw))
        (self.host / "entrenamiento").mkdir()
        (self.host / "entrenamiento" / "20261219-mac.json").write_text('{"spans": []}')
        sync.step(self.host, self.config, device="Mac")
        sync.join(self.guest, f"{self.url}#{self.token}")
        shared = json.loads((self.guest / "draft" / "raw.json").read_text())
        self.assertEqual(shared["source"], "input.wav")  # no host path: the guest locates its own
        self.assertEqual(shared["source_sha256"], "abc")
        self.assertTrue((self.guest / "entrenamiento" / "20261219-mac.json").exists())
        # The guest's own located raw is never replaced, and its snapshots go up.
        (self.guest / "draft" / "raw.json").write_text(json.dumps({**raw, "source": "C:/crudo.wav"}))
        (self.guest / "entrenamiento" / "20261220-pc.json").write_text('{"spans": [[0, 5]]}')
        sync.step(self.guest, sync.read_config(self.guest), device="PC")
        self.assertEqual(json.loads((self.guest / "draft" / "raw.json").read_text())["source"], "C:/crudo.wav")
        sync.step(self.host, self.config, device="Mac")
        self.assertTrue((self.host / "entrenamiento" / "20261220-pc.json").exists())
        self.assertEqual(json.loads((self.host / "draft" / "raw.json").read_text())["source"], raw["source"])

    def test_sona_installs_and_updates_from_the_relay_with_an_invitation(self):
        import hashlib

        from narracut.studio import codex, update

        package = b"PK fake package"
        app = relay.DATA / "app"
        app.mkdir()
        (app / update.package()).write_bytes(package)
        (app / "manifest.json").write_text(json.dumps({"version": "9.0.0", "files": {
            update.package(): {"sha256": hashlib.sha256(package).hexdigest(), "size": len(package)}}}))
        chan = {"url": self.url, "token": self.token}
        with patch.object(update, "current", return_value="0.2.11"):
            entry = update.check(chan)
        self.assertEqual(entry["version"], "9.0.0")
        path = update.download(entry, chan, folder=self.host / "descargas")
        self.assertEqual(path.read_bytes(), package)
        with patch.object(update, "current", return_value="9.0.0"):
            self.assertIsNone(update.check(chan))  # already up to date
        # Without a valid invitation it falls back to the public GitHub release.
        github = {"version": "9.1.0", "name": update.package(), "sha256": "0" * 64, "url": "https://x"}
        with patch.object(update, "from_github", return_value=github) as public, \
                patch.object(update, "current", return_value="0.2.11"):
            self.assertEqual(update.check({"url": self.url, "token": "x" * 43})["version"], "9.1.0")
        public.assert_called_once()
        self.assertTrue(update.newer("0.2.12", "0.2.9"))
        self.assertTrue(codex.older("0.172.0", "0.178.0"))
        self.assertFalse(codex.older("0.178.0", "0.178.0"))

    def test_a_log_is_never_overwritten(self):
        sync.step(self.host, self.config, device="Mac")
        other = sync.Relay(self.url, self.token)
        with self.assertRaises(sync.SyncError) as caught:
            other.put("colaboracion/brahiam.jsonl", b'{"seq":9}\n')
        self.assertEqual(caught.exception.code, 409)
        # A diverged local copy is reported and left as it is, in both directions.
        (self.guest / "colaboracion" / "brahiam.jsonl").write_text('{"seq":7}\n')
        moved = sync.step(self.guest, {**self.config, "host": False}, device="PC")
        self.assertEqual(moved["conflicts"], ["colaboracion/brahiam.jsonl"])
        self.assertEqual((self.guest / "colaboracion" / "brahiam.jsonl").read_text(), '{"seq":7}\n')

    def test_the_relay_refuses_unknown_keys_and_files(self):
        with self.assertRaises(sync.SyncError) as caught:
            sync.Relay(self.url, "x" * 43).files()
        self.assertEqual(caught.exception.code, 401)
        with self.assertRaises(sync.SyncError) as caught:
            sync.Relay(self.url, self.token).put("draft/edit.wav", b"RIFF")  # audio never goes up
        self.assertEqual(caught.exception.code, 404)
        with self.assertRaises(ValueError):
            sync.parse_code("sona.brahiam.com")

    def test_only_the_host_publishes_the_project(self):
        sync.step(self.host, self.config, device="Mac")
        (self.guest / "pendientes.csv").write_text("otra cola\n")
        sync.step(self.guest, {**self.config, "host": False}, device="PC")
        files = sync.Relay(self.url, self.token).files()
        self.assertEqual(files["pendientes.csv"]["size"], len("unidad,riesgo\n1,cascada\n"))
        self.assertEqual((self.guest / "pendientes.csv").read_text(), "unidad,riesgo\n1,cascada\n")
        self.assertEqual(json.loads(sync.Relay(self.url, self.token).get(
            "colaboracion/brahiam.Mac.presence.json")), {"pos": 1})


if __name__ == "__main__":
    unittest.main()


class JoinFromTheCommandLine(unittest.TestCase):
    """What a collaborator's agent runs: invitation + their raw -> a montage that opens."""

    def test_a_new_machine_joins_with_its_own_raw_and_the_project_opens(self):
        import numpy as np
        import soundfile as sf

        from narracut import digest
        from narracut.studio import collab, join, update

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(relay, "DATA", tmp / "relay"))
        self.enterContext(patch.object(relay.Handler, "log_message", lambda *_: None))
        self.enterContext(patch.object(collab, "NAME", tmp / "autor.json"))
        self.enterContext(patch.object(update, "CHANNEL", tmp / "actualizaciones.json"))
        token = relay.create()
        server = ThreadingHTTPServer(("127.0.0.1", 0), relay.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        code = f"http://127.0.0.1:{server.server_port}#{token}"

        host, raw = tmp / "mac", tmp / "theirs" / "input.wav"
        raw.parent.mkdir()
        sf.write(raw, np.zeros(48000), 48000)
        (host / "draft").mkdir(parents=True)
        (host / "colaboracion").mkdir()
        sha = digest(raw)
        meta = {"source": "/Users/brahiam/obra/input.wav", "source_sha256": sha, "frames": 48000}
        (host / "draft" / "raw.json").write_text(json.dumps(meta))
        (host / "draft" / "plan.json").write_text(json.dumps({"source_sha256": sha, "spans": [[0, 48000]]}))
        sync.step(host, {"url": code.split("#")[0], "token": token, "host": True}, device="Mac")

        guest = tmp / "pc"
        got = join.run(code, guest, raw=raw, name="Mark", log=lambda *_: None)
        self.assertEqual(got["colaboras_como"], "Mark")
        self.assertEqual(json.loads((guest / "draft" / "raw.json").read_text())["source"], str(raw.resolve()))
        self.assertFalse(sync.read_config(guest)["host"])
        self.assertEqual(json.loads(update.CHANNEL.read_text())["token"], token)

        other = tmp / "other.wav"
        sf.write(other, np.ones(48000) * 0.1, 48000)
        with self.assertRaises(SystemExit):  # a different recording is refused
            join.run(code, tmp / "pc2", raw=other, log=lambda *_: None)
