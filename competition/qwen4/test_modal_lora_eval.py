import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modal_baseline import ENDPOINT, evaluate_checkpoint
from modal_lora_eval import require_run_path, verify_adapter_gguf
from tool_eval import tasks


class AdapterEvalTest(unittest.TestCase):
    def test_resolves_modal_volume_mount_without_accepting_sibling_paths(self):
        with tempfile.TemporaryDirectory() as scratch:
            backend = Path(scratch) / "backend"
            backend.mkdir()
            mount = Path(scratch) / "mount"
            mount.symlink_to(backend, target_is_directory=True)
            with patch("modal_lora_eval.STORAGE", mount), patch("modal_lora_eval.RUNS", mount / "training"):
                self.assertEqual(
                    require_run_path("training/run/adapter.gguf"), backend.resolve() / "training/run/adapter.gguf"
                )
                with self.assertRaisesRegex(ValueError, "training run artifact"):
                    require_run_path("training/../base.gguf")

    def test_scores_only_when_server_activates_adapter(self):
        cases = tasks()[:1]
        with tempfile.TemporaryDirectory() as scratch:
            adapter = Path(scratch) / "adapter.gguf"
            adapter.touch()
            with (
                patch("modal_baseline.subprocess.Popen") as launch,
                patch("modal_baseline.wait_until_ready"),
                patch("modal_baseline.urlopen") as request,
                patch("modal_baseline.run", return_value={"tasks": 1}) as score,
            ):
                response = request.return_value.__enter__
                response.return_value = io.StringIO(json.dumps([{"path": str(adapter), "scale": 1}]))
                _, reports = evaluate_checkpoint(Path("base.gguf"), 42, 1, {"smoke": cases}, adapter=adapter)
                self.assertEqual(launch.call_args.args[0][-2:], ["--lora", str(adapter)])
                request.assert_called_once_with(f"{ENDPOINT}/lora-adapters", timeout=5)
                score.assert_called_once_with(ENDPOINT, "qwen4", 42, 1, cases)
                self.assertEqual(reports, {"smoke": {"tasks": 1}})

                score.reset_mock()
                response.return_value = io.StringIO(json.dumps([{"path": str(adapter), "scale": 0}]))
                with self.assertLogs("modal_baseline", "ERROR"), self.assertRaisesRegex(RuntimeError, "scale 1"):
                    evaluate_checkpoint(Path("base.gguf"), 42, 1, {"smoke": cases}, adapter=adapter)
                score.assert_not_called()

    def test_rejects_gguf_that_dropped_a_peft_tensor(self):
        with tempfile.TemporaryDirectory() as scratch:
            adapter = Path(scratch) / "adapter.gguf"
            adapter.write_bytes(struct.pack("<4sIQ", b"GGUF", 3, 80))
            verify_adapter_gguf(adapter, 80)
            with self.assertRaisesRegex(ValueError, "all PEFT tensors"):
                verify_adapter_gguf(adapter, 82)
