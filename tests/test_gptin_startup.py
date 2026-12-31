import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from scripts import pc, server


class Startup(unittest.TestCase):
    def test_direct_launcher(self):
        with patch.object(pc, "invoke") as invoke:
            pc.main(["serve", "--safe-cpu", "--personal"])
            invoke.assert_called_once_with("server", "--auto-device", "--safe-cpu", "--personal")

    def test_memory_guard(self):
        with self.assertRaises(SystemExit):
            server.check_ram("Qwen/Qwen2.5-1.5B-Instruct", 4.0)
        server.check_ram("Qwen/Qwen2.5-0.5B-Instruct", 4.0)

    def test_cpu_placement(self):
        torch, loader, stats = MagicMock(), MagicMock(), MagicMock()
        torch.__version__ = "mock"
        stats.virtual_memory.return_value.available = 9 * 1024**3
        loader.load_olmoe_checkpoint.return_value = MagicMock(), MagicMock()
        with patch.dict(os.environ), patch.dict(sys.modules, {
            "torch": torch, "psutil": stats, "nanochat.checkpoint_manager": loader
        }):
            server.load(False, True, "Qwen/Qwen2.5-1.5B-Instruct")
            loader.load_olmoe_checkpoint.assert_called_once_with(
                "Qwen/Qwen2.5-1.5B-Instruct", device_map={"": "cpu"},
                dtype=torch.float32, attn_implementation="eager")
            torch.set_num_threads.assert_called_once_with(1)
            self.assertFalse(torch.backends.mkldnn.enabled)

    def test_win32_auto_probe_before_listening(self):
        args = SimpleNamespace(safe_cpu=False, quantized=False, auto_device=True,
                               personal=False, model=None, port=8080)
        torch, uvicorn = MagicMock(), MagicMock()
        torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch":torch, "uvicorn":uvicorn}), \
             patch.object(sys, "platform", "win32"), patch.object(server, "load") as load:
            generate = load.return_value.return_value
            generate.return_value = ("", "stop", {"completion_tokens": 0})
            with self.assertRaises(RuntimeError):
                server.start(args)
            load.assert_called_once_with(False, True, None)
            uvicorn.run.assert_not_called()
            generate.return_value = ("Hi", "stop", {"completion_tokens": 1})
            server.start(args)
            uvicorn.run.assert_called_once()
