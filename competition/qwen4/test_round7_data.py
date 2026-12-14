"""Training and opt-in client contracts. No calls to services or models."""

import unittest

import prepare_round7
import round1_drills
import round3_drills
import round7_drills
from read_only_client.read_only import Session


class DataTest(unittest.TestCase):
    def test_mixture(self):
        def sample(name):
            return {"task_id": name, "prompt": [], "completions": [[], []], "rewards": [1, 0]}

        rd1 = [sample("first")]
        rd3 = [sample(k) for k in ("fact3_1", "gwc3_1", "first")]
        rows = prepare_round7.combine(rd1, rd3)
        self.assertEqual([r["task_id"] for r in rows], ["fact3_1", "gwc3_1", "fact3_1_dup", "first"])
        self.assertEqual(rows[0]["rewards"], [1.0, 0.0])
        self.assertEqual(rd3[0]["task_id"], "fact3_1")
        self.assertEqual(rows, prepare_round7.combine(rd1, rd3))

    def test_synthetic_sources(self):
        self.assertEqual(len(round1_drills.all_grpo_tasks()), 264)
        self.assertEqual(len(round3_drills.build_gwc3_tasks()), 64)
        self.assertEqual(len(round7_drills.build_gwc4_tasks()), 64)
        previous = {r["prompt_text"] for r in round3_drills.build_fact_prompts()}
        final = {r["prompt_text"] for r in round7_drills.build_fact_prompts_r7()}
        self.assertEqual((len(previous), len(final)), (160, 192))
        # These are both training pools. The later model was queried again on 113 prompts.
        self.assertEqual(len(previous & final), 113)
        previous_gold = {r["prompt_text"]: r["gold"] for r in round3_drills.build_fact_prompts()}
        final_gold = {r["prompt_text"]: r["gold"] for r in round7_drills.build_fact_prompts_r7()}
        self.assertTrue(all(previous_gold[k] == final_gold[k] for k in previous & final))

    def test_default_client_preserves_records(self):
        calls = []

        def infer(messages, **params):
            calls.append((messages, params))
            return {"role": "assistant", "content": "answer"}

        with self.assertRaises(ValueError):
            Session(infer, enhanced=True)
        request = [{"role": "user", "content": "Show the records."}, {"role": "tool", "content": '[{"n":2},{"n":1}]'}]
        session = Session(infer)
        self.assertEqual(session.step(request, [])["content"], "answer")
        self.assertEqual([r[0] for r in calls], [request])
        self.assertEqual(calls[0][1]["id_slot"], 0)
