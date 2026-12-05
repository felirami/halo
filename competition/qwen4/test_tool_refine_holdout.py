import json
import unittest
from collections import Counter

from modal_lora_eval import case_manifest_sha256
from tool_data import confirmation_tasks, dev_tasks, fresh_tasks, training_rows
from tool_eval import TOOLS, holdout_tasks, tasks
from tool_refine_holdout import refinement_holdout_tasks


class RefinementHoldoutTest(unittest.TestCase):
    def test_case_manifest_is_frozen_and_diverse(self):
        cases = refinement_holdout_tasks()
        self.assertEqual(
            case_manifest_sha256(cases), "93b83fd4940dc1bbefed2d98a060619f96999c2a0b9bc25cd90f6a1258adcdf0"
        )
        self.assertEqual(len({case.name for case in cases}), 40)
        self.assertEqual(len({case.prompt for case in cases}), 40)
        self.assertEqual(len({case.answer for case in cases}), 40)
        self.assertEqual(Counter(len(case.steps) for case in cases), {1: 10, 2: 15, 3: 15})

    def test_every_expected_call_matches_the_case_schema(self):
        for case in refinement_holdout_tasks():
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in case.tools}
            self.assertGreater(len(schemas), len(case.steps))
            self.assertNotIn(case.answer, case.prompt)
            for step in case.steps:
                schema = schemas[step.name]
                self.assertEqual(set(step.arguments), set(schema["required"]))
                self.assertTrue(all(isinstance(value, str) for value in step.arguments.values()))
            self.assertTrue(all(case.answer not in json.dumps(step.result) for step in case.steps[:-1]))
            self.assertIn(case.answer, json.dumps(case.steps[-1].result))

    def test_tool_schemas_do_not_cross_prior_splits(self):
        prior_suites = (*tasks(), *holdout_tasks(), *dev_tasks(), *fresh_tasks(), *confirmation_tasks())
        prior_tool_lists = [
            *(case.tools or TOOLS for case in prior_suites),
            *(row["tools"] for row in training_rows(include_identifier_examples=True)),
        ]
        prior = {tool["function"]["name"] for tools in prior_tool_lists for tool in tools}
        own = {tool["function"]["name"] for case in refinement_holdout_tasks() for tool in case.tools}
        self.assertTrue(own.isdisjoint(prior))
