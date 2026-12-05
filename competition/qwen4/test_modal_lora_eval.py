import io
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from modal_baseline import ENDPOINT, evaluate_checkpoint
from modal_lora_eval import (
    file_sha256,
    main,
    require_run_path,
    require_score_adapter,
    score_adapter,
    verify_adapter_gguf,
)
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

    def test_scores_suites_with_different_lengths_on_one_server(self):
        cases = tasks()[:3]
        suites = {"short": cases[:1], "long": cases}
        with (
            patch("modal_baseline.subprocess.Popen"),
            patch("modal_baseline.wait_until_ready"),
            patch("modal_baseline.run", side_effect=({"tasks": 1}, {"tasks": 2})) as score,
        ):
            _, reports = evaluate_checkpoint(Path("base.gguf"), 42, 2, suites)
        self.assertEqual(
            score.call_args_list, [call(ENDPOINT, "qwen4", 42, 1, cases[:1]), call(ENDPOINT, "qwen4", 42, 2, cases)]
        )
        self.assertEqual(reports, {"short": {"tasks": 1}, "long": {"tasks": 2}})

    def test_rejects_gguf_that_dropped_a_peft_tensor(self):
        with tempfile.TemporaryDirectory() as scratch:
            adapter = Path(scratch) / "adapter.gguf"
            adapter.write_bytes(struct.pack("<4sIQ", b"GGUF", 3, 80))
            verify_adapter_gguf(adapter, 80)
            with self.assertRaisesRegex(ValueError, "all PEFT tensors"):
                verify_adapter_gguf(adapter, 82)

    def test_refinement_requires_reference_and_limits_extra_candidates_to_dev(self):
        with self.assertRaisesRegex(ValueError, "reference adapter"):
            main("new", suite="refine-fresh")
        with self.assertRaisesRegex(ValueError, "development|refine-dev"):
            main("new", suite="refine-fresh", reference_adapter_path="reference", extra_adapter_paths="another")
        with self.assertRaisesRegex(ValueError, "distinct candidate"):
            main("new", suite="refine-dev", reference_adapter_path="reference", extra_adapter_paths="new")

    def test_refinement_checks_hash_and_stages_the_common_base_once(self):
        cases = {"refine-dev": tasks()[:1]}
        with tempfile.TemporaryDirectory() as scratch:
            volume = Path(scratch)
            base = volume / "base.gguf"
            base.write_bytes(b"base")
            root = volume / "runs"
            root.mkdir()
            reference, adapted, extra = [root / name for name in ("ref.gguf", "candidate.gguf", "extra.gguf")]
            for path in (reference, adapted, extra):
                path.write_bytes(path.name.encode())
            reference_export = {"file": str(reference), "sha256": file_sha256(reference)}
            extra_export = {"file": str(extra), "sha256": file_sha256(extra)}
            with (
                patch("modal_lora_eval.STORAGE", volume),
                patch("modal_lora_eval.RUNS", root),
                patch("modal_lora_eval.BASE", base),
                patch("modal_lora_eval.BASE_BYTES", base.stat().st_size),
                patch("modal_lora_eval.cuda_devices", return_value="mocked cuda"),
                patch("modal_lora_eval.shutil.copyfile", wraps=shutil.copyfile) as stage,
                patch("modal_lora_eval.evaluate_checkpoint") as evaluate,
            ):
                evaluate.side_effect = [(1.0, {"refine-dev": {"tool_successes": score}}) for score in (0, 1, 2)]
                report = score_adapter.local(
                    str(adapted),
                    "refine-dev",
                    cases,
                    42,
                    False,
                    adapter_sha256=file_sha256(adapted),
                    reference_adapter=reference_export,
                    extra_adapters=(extra_export,),
                )
                stage.assert_called_once()
                paths = [call.args[0] for call in evaluate.call_args_list]
                self.assertEqual(len(set(paths)), 1)
                self.assertEqual(
                    [call.kwargs["adapter"] for call in evaluate.call_args_list],
                    [
                        reference.resolve(),
                        adapted.resolve(),
                        extra.resolve(),
                    ],
                )
                self.assertEqual(report["reference"]["tool_successes"], 0)
                self.assertEqual(report["adapted"]["tool_successes"], 1)
                self.assertEqual(report["extra_adapted"][0]["score"]["tool_successes"], 2)
                with self.assertRaisesRegex(ValueError, "changed after export"):
                    require_score_adapter(str(adapted), base.stat().st_size, "wrong digest")
