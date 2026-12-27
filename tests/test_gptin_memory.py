import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from nanochat import memory
from nanochat.releases import home, save
from scripts import learn
from scripts.memory import draft, research
from scripts.server import create_app


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, GPTIN_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_review_correct_and_forget(self):
        first = memory.record("What does Neway manufacture?", "Wrong answer")
        self.assertEqual(learn.collect({}), [])
        memory.approve(first, "OT tables")
        self.assertEqual(learn.collect({}), [("What does Neway manufacture?", "OT tables")])
        second = memory.record("WHAT does Neway manufacture?", "OT lights", approved=True)
        self.assertEqual(len(memory.approved_pairs()), 1)
        prompt = [{"role": "user", "content": "Neway products?"}]
        self.assertIn("OT lights", memory.contextualize(prompt)[0]["content"])
        self.assertEqual(prompt[0]["content"], "Neway products?")
        memory.forget(second)
        self.assertEqual(learn.collect({}), [])

    def test_filter(self):
        for text in ("abc@example.com", "OTP 333333", "password=hunter2", "9876543210", "sk-abcdef12345", "", "!!!"):
            self.assertIsNone(memory.record("Question?", text))
        self.assertFalse(memory.recent())

    def test_chat_correction_reaches_dataset(self):
        modules = {m: MagicMock() for m in ("torch", "nanochat.checkpoint_manager", "nanochat.engine")}
        modules["nanochat.checkpoint_manager"].OLMOE_INSTRUCT = "example/model"
        modules["nanochat.checkpoint_manager"].load_olmoe_checkpoint.return_value = (MagicMock(), MagicMock())
        engine = modules["nanochat.engine"].OLMoEEngine.return_value
        engine.complete.return_value = ("Wrong", 1)
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["chat"]):
            sys.modules.pop("scripts.olmoe_chat", None)
            import importlib
            chat = importlib.import_module("scripts.olmoe_chat")
            with patch("builtins.input", side_effect=["Business name?", "/correct Neway", "/exit"]):
                chat.main()
        (home() / "holdout.jsonl").write_text(
            '{"question":"Test one","answer":"1"}\n{"question":"Test two","answer":"2"}\n')
        with patch.object(learn, "run") as train, patch.object(learn, "evaluate", side_effect=[set(), {1}]):
            learn.cycle({}, [])
            dataset = Path(train.call_args.args[4])
            self.assertEqual(json.loads(dataset.read_text())["messages"][-1]["content"], "Neway")

    def test_holdout_protected(self):
        memory.record("Question one", "test", approved=True)
        (home() / "holdout.jsonl").write_text(
            '{"question":"Question one","answer":"1"}\n{"question":"Test two","answer":"2"}\n')
        with self.assertRaisesRegex(ValueError, "Holdout"):
            learn.cycle({}, [])

    def test_api_storage(self):
        def prepare(req):
            def generate(emit):
                if emit:
                    emit("example")
                return "example", "stop", {}
            return generate
        client = TestClient(create_app(prepare))
        body = {"messages": [{"role":"user","content":"First prompt"}]}
        url = "/v1/chat/completions"
        client.post(url, json=body)
        self.assertEqual(memory.recent(), [])
        for stream in (False, True):
            body["messages"][0]["content"] = "Prompt " + str(stream)
            response = client.post(url, json=dict(body, store=True, stream=stream))
            self.assertEqual(response.status_code, 200)
        self.assertEqual(len(memory.recent()), 2)
        self.assertEqual(memory.approved_pairs(), [])

    def test_personal_server_requires_opt_in(self):
        memory.record("What is our product?", "Red lamp", approved=True)
        def prepare(req):
            return lambda emit: (req.messages[-1].content, "stop", {})
        for personal, store in [(False,True), (True,False), (True,True)]:
            client = TestClient(create_app(prepare, personal))
            body = {"store":store,"messages":[{"role":"user","content":"What is our product?"}]}
            text = client.post("/v1/chat/completions", json=body).text
            self.assertEqual("Red lamp" in text, personal and store)

    def test_draft_requires_explicit_selection(self):
        row = memory.record("What is red?", "Private reply")
        save(home() / "settings.json", {"teacher":"demo"})
        with patch.object(learn, "teacher_request", return_value="A colour") as ask:
            learn.collect({"teacher":"demo"})
            ask.assert_not_called()
            suggestion = draft(row)
            self.assertEqual(ask.call_args.args[0], "What is red?")
            self.assertNotIn("Private reply", str(ask.call_args))
        self.assertEqual(memory.approved_pairs(), [])
        memory.approve(suggestion)
        self.assertEqual(memory.approved_pairs(), [("What is red?", "A colour")])

    def test_public_research_pending_and_cached(self):
        (home() / "topics.txt").write_text("Solar panel\n")
        with patch("scripts.memory.urlopen") as fetch:
            page = dict(lastrevid=42, extract="Solar panels convert sunlight into power.")
            fetch.return_value.__enter__.return_value.read.return_value = json.dumps({"query":{"pages":[page]}})
            research()
            research()
            fetch.assert_called_once()
        self.assertIn("oldid=42", memory.recent()[0]["source"])
        self.assertFalse(learn.collect({}))
