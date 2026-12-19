import threading
import unittest
from queue import Queue
from unittest.mock import Mock, patch

from narracut.studio import astra, codex


class CodexTests(unittest.TestCase):
    def setUp(self):
        self.client = codex.Client.__new__(codex.Client)
        self.client.streams = {}
        self.client.cwd = "."
        self.client.login = Queue()
        self.client.rpc = Mock()
        self.stop = threading.Event()

    def test_existing_session(self):
        with (
            patch.object(codex, "candidates", return_value=["codex"]),
            patch.object(
                codex.subprocess, "check_output", return_value="codex-cli 1.2"
            ),
            patch.object(codex, "Client") as client,
        ):
            client.return_value.account = "chatgpt"
            notify = Mock()
            self.assertIs(codex.discover(notify), client.return_value)
            notify.assert_called_once_with("account", "1.2")
            client.return_value.authenticate.assert_not_called()

    def test_reuses_a_session_signed_in_in_another_codex_folder(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "otro-codex"
            other.mkdir()
            (other / "auth.json").write_text("{}")
            signed_out, signed_in = Mock(account=None), Mock(account="chatgpt")
            with (
                patch.object(codex, "candidates", return_value=["codex"]),
                patch.object(codex.subprocess, "check_output", return_value="codex-cli 1.2"),
                patch.object(codex, "homes", return_value=[other]),
                patch.object(codex, "Client", side_effect=[signed_out, signed_in]) as client,
            ):
                self.assertIs(codex.discover(Mock()), signed_in)
            self.assertEqual(client.call_args_list[1].args, ("codex", other))
            signed_out.close.assert_called_once()

    def test_no_installer_when_not_found(self):
        with (
            patch.object(codex, "candidates", return_value=[]),
            patch.object(codex, "install") as install,
        ):
            self.assertIsNone(codex.discover(Mock()))
            install.assert_not_called()

    def test_login_checks_completion_and_account(self):
        self.client.account = None
        self.client.rpc.side_effect = [
            {"authUrl": "https://auth.openai.com/", "loginId": "ok"},
            {"account": {"type": "chatgpt"}},
        ]
        for i in ("stale", "ok"):
            self.client.login.put({"params": {"loginId": i, "success": True}})
        browser = Mock()
        self.client.authenticate(browser, self.stop)
        browser.assert_called_once_with("https://auth.openai.com/")
        self.assertEqual(self.client.account, "chatgpt")

    def test_a_revoked_session_asks_to_sign_in_instead_of_failing(self):
        # Codex answers account/read with an error when its refresh token was revoked.
        revoked = {"id": 2, "error": {"code": -32603, "message": "Your access token could not be "
                   "refreshed because your refresh token was revoked. Please log out and sign in again."}}
        self.client.call = Mock(side_effect=[revoked, {"id": 3, "result": {}}])
        self.assertIsNone(self.client.read_account())
        self.assertEqual(self.client.call.call_args_list[1].args[0], "account/logout")
        self.client.call = Mock(return_value={"id": 4, "result": {"account": {"type": "chatgpt"}}})
        self.assertEqual(self.client.read_account(), "chatgpt")

    def test_model_pagination(self):
        self.client.rpc.side_effect = [
            {"data": [], "nextCursor": "2"},
            {"data": [{"model": astra.MODEL, "inputModalities": ["text"]}]},
        ]
        self.assertEqual(self.client.check_model(), ["text"])

    def test_rejects_model_switch(self):
        self.client.rpc.return_value = {"model": "other", "modelProvider": "openai"}
        with self.assertRaises(ValueError):
            self.client.thread()

    def test_stream_ignores_stale_turn_and_private_reasoning(self):
        def start(_method, _params):
            q = self.client.streams["thread"]
            for method, data in [
                ("item/agentMessage/delta", {"turnId": "old", "delta": "stale"}),
                ("item/started", {"item": {"type": "reasoning"}}),
                ("item/reasoning/textDelta", {"delta": "ignore"}),
                ("item/agentMessage/delta", {"delta": "Ho"}),
                ("item/agentMessage/delta", {"delta": "la"}),
                ("turn/completed", {"turn": {"id": "now", "status": "completed"}}),
            ]:
                q.put({"method": method, "params": {"turnId": "now", **data}})
            return {"turn": {"id": "now"}}

        self.client.rpc.side_effect = start
        received = []
        result = self.client.turn(
            "thread", [], lambda k, v: received.append((k, v)), self.stop
        )
        self.assertEqual(result, "Hola")
        self.assertEqual(
            received, [("thinking", True), ("delta", "Ho"), ("delta", "la")]
        )
        self.assertFalse(self.client.streams)

    def test_interrupt(self):
        self.client.rpc.return_value = {"turn": {"id": "now"}}
        self.stop.set()
        self.client.turn("thread", [], Mock(), self.stop)
        self.client.rpc.assert_called_with(
            "turn/interrupt", {"threadId": "thread", "turnId": "now"}
        )

    def test_visible_audio_models_and_supported_efforts(self):
        self.client.rpc.side_effect = [
            {
                "data": [
                    {"model": astra.MODEL, "inputModalities": ["text", "audio"]},
                    {"model": "vision", "inputModalities": ["text", "image"]},
                ],
                "nextCursor": "more",
            },
            {
                "data": [
                    {
                        "model": "new",
                        "inputModalities": ["text", "audio"],
                        "supportedReasoningEfforts": [
                            {"reasoningEffort": "medium"},
                            {"reasoningEffort": "high"},
                        ],
                        "defaultReasoningEffort": "medium",
                    },
                    {
                        "model": "hidden",
                        "hidden": True,
                        "inputModalities": ["text", "audio"],
                    },
                ]
            },
        ]
        rows = self.client.catalog()
        self.assertEqual(list(rows), [astra.MODEL, "new"])
        self.assertEqual(rows["new"]["levels"], ["medium", "high"])
        self.assertEqual(rows["new"]["default"], "medium")
        self.assertIsNone(rows[astra.MODEL]["default"])

    def test_turn_forwards_chosen_model_and_level(self):
        self.client.model = "future-audio"
        self.client.effort = "medium"
        self.client.rpc.return_value = {"turn": {"id": "turn"}}
        self.stop.set()
        self.client.turn("conversation", [], Mock(), self.stop)
        name, params = self.client.rpc.call_args_list[0].args
        self.assertEqual(name, "turn/start")
        self.assertEqual(
            (params["model"], params["effort"]), ("future-audio", "medium")
        )

    def test_audio_thread_checks_selected_model(self):
        self.client.model = "new"
        self.client.rpc.return_value = {
            "model": "new",
            "modelProvider": "openai",
            "thread": {"id": "thread"},
        }
        self.assertEqual(self.client.thread(True), "thread")
        self.assertEqual(self.client.rpc.call_args.args[1]["model"], "new")

    def test_tool_turn_keeps_final_answer_after_streamed_commentary(self):
        def start(_method, _params):
            q = self.client.streams["thread"]
            for method, data in [
                ("item/agentMessage/delta", {"itemId": "intro", "delta": "Buscando…"}),
                (
                    "item/completed",
                    {
                        "item": {
                            "type": "agentMessage",
                            "text": "Buscando…",
                            "id": "intro",
                        }
                    },
                ),
                (
                    "item/tool/call",
                    {
                        "tool": "buscar_audio",
                        "arguments": {},
                        "supportedResultFormat": "structuredContent",
                    },
                ),
                (
                    "item/completed",
                    {
                        "item": {
                            "type": "agentMessage",
                            "text": "Encontré un archivo.",
                            "id": "result",
                        }
                    },
                ),
                ("turn/completed", {"turn": {"id": "now", "status": "completed"}}),
            ]:
                q.put({"method": method, "id": 5, "params": {"turnId": "now", **data}})
            return {"turn": {"id": "now"}}

        self.client.rpc.side_effect = start
        self.client.write = Mock()
        tools = Mock()
        tools.run.return_value = {"resultados": []}
        received = []
        result = self.client.turn(
            "thread", [], lambda k, v: received.append((k, v)), self.stop, tools
        )
        self.assertEqual(result, "Buscando…\n\nEncontré un archivo.")
        self.assertEqual("".join(v for k, v in received if k == "delta"), result)
        self.client.write.assert_called_once_with(
            {
                "id": 5,
                "result": {"success": True, "structuredContent": {"resultados": []}},
            }
        )


class ReaderRobustness(unittest.TestCase):
    def test_stray_lines_are_skipped_and_a_dead_reader_fails_fast(self):
        import json
        import threading
        from queue import Queue
        from types import SimpleNamespace

        from narracut.studio.codex import Client

        c = Client.__new__(Client)
        reply = {"id": 1, "result": {"ok": True}}
        c.process = SimpleNamespace(
            stdout=iter(["Warning: update available\n", json.dumps(reply) + "\n"]),
            poll=lambda: None,
        )
        c.pending, c.streams, c.login = {1: Queue()}, {}, Queue()
        c.lock, c.dead = threading.Lock(), False
        c.read()
        self.assertEqual(c.pending[1].get_nowait(), reply)
        self.assertTrue(c.dead)
        with self.assertRaises(RuntimeError):
            c.write({"method": "x"})
