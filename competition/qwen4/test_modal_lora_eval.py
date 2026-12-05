import io
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from modal_baseline import ENDPOINT, evaluate_checkpoint
from modal_lora_eval import (
    file_sha256,
    main,
    precision,
    rank_precision_candidates,
    require_run_path,
    require_score_adapter,
    score_adapter,
    verify_adapter_gguf,
)
from tool_eval import tasks
from tool_lora_checkpoints import REFINED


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

    def test_precision_ranks_repairs_then_dev_metrics_then_earliest_step(self):
        checkpoints = {f"checkpoint-{step}": step for step in (8, 7, 6, 5, 2)}
        arms = [
            {
                "adapter": {"file": path},
                "suites": {
                    "prior-misses": {"tool_successes": repairs},
                    "development": {"tool_successes": calls, "task_successes": answers},
                },
            }
            for path, (repairs, calls, answers) in zip(
                checkpoints, [(3, 20, 20), (4, 17, 17), (4, 18, 15), (4, 18, 16), (4, 18, 16)], strict=True
            )
        ]
        self.assertEqual([rank["step"] for rank in rank_precision_candidates(checkpoints, arms)], [2, 5, 6, 7, 8])

    def test_precision_locks_before_fresh_and_retries_only_fresh(self):
        cases = tasks()
        suites = {"development": cases[:5], "prior-misses": cases[5:9], "fresh": cases}
        paths = ["qwen4-tool-lora/continuation/halo/checkpoint-2", "qwen4-tool-lora/continuation/halo/checkpoint-4"]
        reference = {
            "file": f"{REFINED.directory}/lora.gguf",
            "sha256": REFINED.gguf_sha256,
            "peft_weights_sha256": REFINED.weights_sha256,
            "peft_config_sha256": REFINED.config_sha256,
        }
        exports = [reference, *({"file": f"{path}/lora.gguf", "sha256": str(i)} for i, path in enumerate(paths))]
        scorer = Mock()
        fresh_attempts = []

        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch)
            selection_path = output / "selection.json"

            def score(adapters, scheduled, seed):
                self.assertEqual(seed, 42)
                if "fresh" in scheduled:
                    self.assertEqual(adapters, [reference, exports[2]])
                    lock = json.loads(selection_path.read_text())
                    self.assertEqual(lock["config"]["candidate_paths"], paths)
                    self.assertEqual(lock["config"]["case_manifests"]["fresh"]["cases"], 40)
                    fresh_attempts.append(file_sha256(selection_path))
                    if len(fresh_attempts) == 1:
                        raise TimeoutError("simulated lost worker")
                else:
                    self.assertFalse(selection_path.exists())
                    self.assertEqual(set(scheduled), {"development", "prior-misses"})
                return {
                    "runtime": {"llama_build": "b13004"},
                    "arms": [
                        {
                            "adapter": metadata,
                            "combined_weight_bytes": 20_520_154_192,
                            "suites": {name: {"tool_successes": count, "task_successes": count} for name in scheduled},
                        }
                        for count, metadata in enumerate(adapters, start=1)
                    ],
                }

            scorer.score.remote.side_effect = score
            with (
                patch("modal_lora_eval.precision_case_suites", return_value=suites),
                patch("modal_lora_eval.PrecisionScorer", return_value=scorer),
                patch("modal_lora_eval.export_adapter") as exporter,
            ):
                exporter.remote.side_effect = exports
                precision(",".join(paths), scratch, minimum_repairs=4)
                self.assertTrue((output / "development.json").is_file())
                self.assertTrue((output / "prior-misses.json").is_file())
                self.assertFalse((output / "fresh.json").exists())
                with self.assertRaisesRegex(TimeoutError, "lost worker"):
                    precision(",".join(paths), scratch)
                precision(",".join(paths), scratch)
                self.assertEqual(exporter.remote.call_count, len(exports))
                self.assertEqual(scorer.score.remote.call_count, 3)
            report = json.loads((output / "fresh.json").read_text())
            self.assertEqual(fresh_attempts, [report["selection_sha256"]] * 2)
            self.assertEqual(report["reference"]["tool_successes"], 1)
            self.assertEqual(report["adapted"]["tool_successes"], 2)
