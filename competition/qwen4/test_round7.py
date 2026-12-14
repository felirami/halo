"""Offline contract checks for the frozen entry point."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bundle_round7
import round7_runtime
import score_round7
import tool_eval


class FrozenTest(unittest.TestCase):
    def test_package_and_scales(self):
        meta = score_round7.lockfile()
        paths = {k: Path(v["file"]) for k, v in meta["package"].items()}
        paths["ref1"] = Path("bf16")
        self.assertEqual(sum(v["bytes"] for v in meta["package"].values()), 13647568288)
        self.assertEqual(meta["seeds"], [42, 43, 44])
        self.assertEqual(score_round7.settings("base", paths), (paths["ref1"], {}))
        self.assertEqual(score_round7.settings("compressed", paths), (paths["A"], {}))
        self.assertEqual(
            score_round7.settings("trained", paths), (paths["A"], {str(paths["tool"]): 1.0, str(paths["word"]): 1.5})
        )

    def test_changed_file_aborts(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "one"
            data.write_bytes(b"x")
            sha = hashlib.sha256(b"x").hexdigest()
            self.assertEqual(round7_runtime.check(data, sha, 1), data)
            data.write_bytes(b"y")
            with self.assertRaises(ValueError):
                round7_runtime.check(data, sha, 1)
        with self.assertRaises(ValueError):
            score_round7.tasks(b"{}", score_round7.lockfile()["eval_sha256"])

    def test_no_raw_output_and_no_partial_credit(self):
        sample = tool_eval.Task("test", "synthetic", (), "correct", tools=())
        with patch.object(
            tool_eval, "chat_request", side_effect=[{"content": "correct"}, {"content": "wrong and private"}]
        ):
            result = score_round7.score("unused", {"example": [sample, sample]}, 42)
        self.assertEqual(result["example"]["exact_bits"], "10")
        self.assertEqual(result["example"]["tool_bits"], "11")
        self.assertNotIn("private", json.dumps(result))

    def test_bundle_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bundle_round7.bundle(Path(tmp) / "one"), bundle_round7.bundle(Path(tmp) / "two"))
