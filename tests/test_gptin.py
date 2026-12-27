import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts import learn
from nanochat.releases import active_model, DEFAULT, home, save, folder, state


class LearningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, GPTIN_HOME=temp.name)
        env.start()
        self.addCleanup(env.stop)
        (home() / "inbox").mkdir()
        self.inbox = home() / "inbox" / "train.jsonl"
        self.inbox.write_text('{"question":"A","answer":"1"}\n' * 2)
        (home() / "holdout.jsonl").write_text(
            '{"question":"B","answer":"2"}\n{"question":"C","answer":"3"}\n')

    def attempt(self, *scores, **options):
        with patch.object(learn, "run") as run, patch.object(learn, "evaluate", side_effect=scores):
            learn.cycle({}, [], **options)
            return run.call_args_list

    def test_switch_and_restore(self):
        self.attempt(set(), {0})
        first = active_model()
        self.assertNotEqual(first, DEFAULT)
        save(home() / "settings.json", {"model": "other/model"})
        self.assertEqual(active_model(), "other/model")
        save(home() / "settings.json", {"model": DEFAULT})
        self.assertEqual(active_model(), first)

    def test_continue_and_chain(self):
        self.attempt(set(), {0})
        parent = active_model()
        calls = self.attempt({0}, {0, 1}, rl=True)
        self.assertEqual(calls[0].args[2], parent)
        self.assertEqual(calls[1].args[2], calls[0].args[6])
        self.assertTrue(active_model().endswith("rl"))

    def test_reject_regression(self):
        self.attempt({0}, {1})
        self.assertEqual(active_model(), DEFAULT)
        self.assertEqual(self.attempt({0}), [])

    def test_rollback_on_regression(self):
        self.attempt({0}, {0, 1})
        self.attempt(set(), {0})
        self.assertEqual(active_model(), DEFAULT)
        self.assertFalse(state(folder(DEFAULT))["history"])

    def test_failed_load_requires_verified_fallback(self):
        self.attempt(set(), {0})
        error = subprocess.CalledProcessError(1, "worker")
        with self.assertRaises(subprocess.CalledProcessError):
            self.attempt(error, error)
        self.assertNotEqual(active_model(), DEFAULT)
        self.attempt(error, set())
        self.assertEqual(active_model(), DEFAULT)

    def test_no_duplicate_training(self):
        self.assertEqual(learn.collect({}), [("A", "1")])
        self.attempt(set(), {0})
        self.assertEqual(self.attempt({0}), [])

    def test_holdout_excluded(self):
        self.inbox.write_text('{"question":" b ","answer":"2"}')
        with self.assertRaises(ValueError):
            self.attempt()

    def test_teacher_opt_in_and_cache(self):
        (home() / "inbox" / "notes.txt").write_text("test")
        with patch.object(learn, "teacher", return_value=[{"question":"Q","answer":"test"}]) as teacher:
            learn.collect({})
            teacher.assert_not_called()
            for _ in range(2):
                self.assertIn(("Q", "test"), learn.collect({"teacher":"custom"}))
            teacher.assert_called_once()

    def test_one_shot_controls(self):
        modules = {m: MagicMock() for m in ("torch", "nanochat.checkpoint_manager", "nanochat.engine")}
        with patch.dict(sys.modules, modules):
            from scripts import olmoe_chat
            for prompt in ("", "/reset", "   ", "/exit"):
                with patch.object(sys, "argv", ["chat", "-p", prompt]), self.assertRaises(SystemExit):
                    olmoe_chat.main()
            modules["nanochat.checkpoint_manager"].load_olmoe_checkpoint.assert_not_called()

    def test_legacy_scripts(self):
        import re
        for script in Path("runs").glob("*.sh"):
            for line in script.read_text().splitlines():
                if re.search(r"scripts\.(base_train|chat_sft|chat_eval|chat_cli|chat_rl|infer_bench)\b", line):
                    self.assertIn("--backend nanochat", line)


if __name__ == "__main__":
    unittest.main()
