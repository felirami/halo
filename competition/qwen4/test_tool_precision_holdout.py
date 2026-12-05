"""Pin the precision evaluation manifests and check their input isolation."""

import json
import unittest
from collections import Counter

from modal_lora_eval import case_manifest_sha256
from tool_data import confirmation_tasks, dev_tasks, fresh_tasks, training_rows
from tool_eval import SYSTEM_MESSAGE, TOOLS, holdout_tasks, tasks
from tool_precision_data import precision_rows
from tool_precision_holdout import precision_dev_tasks, precision_holdout_tasks, precision_regression_tasks
from tool_refine_data import refinement_dev_tasks, refinement_rows
from tool_refine_holdout import refinement_holdout_tasks


def _tool_names(tool_lists):
    return {schema["function"]["name"] for tools in tool_lists for schema in tools}


class PrecisionHoldoutTest(unittest.TestCase):
    def test_manifests_and_workflow_depths_are_frozen(self):
        suites = (
            (
                precision_dev_tasks(),
                24,
                {1: 5, 2: 13, 3: 6},
                "4f341ce09a4dc510488239cef86b8240197df5f2d4ab3ed498c9494591affbb7",
            ),
            (
                precision_holdout_tasks(),
                40,
                {1: 10, 2: 15, 3: 15},
                "32a0abfbe7fb9ad50696de67c61b4c3fb60d897bb76b3bac10a6bab00c8c4205",
            ),
        )
        for cases, size, depths, digest in suites:
            with self.subTest(size=size):
                self.assertEqual(case_manifest_sha256(cases), digest)
                self.assertEqual(len(cases), size)
                self.assertEqual(Counter(len(case.steps) for case in cases), depths)
                self.assertEqual(len({case.name for case in cases}), size)
                self.assertEqual(len({case.prompt for case in cases}), size)
                self.assertEqual(len({case.answer for case in cases}), size)

    def test_calls_have_exact_arguments_and_observable_evidence(self):
        for case in (*precision_dev_tasks(), *precision_holdout_tasks()):
            with self.subTest(case=case.name):
                self.assertEqual(case.system_message, SYSTEM_MESSAGE)
                tools = case.tools or ()
                schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
                self.assertGreater(len(schemas), len(case.steps))
                self.assertEqual(len(schemas), len(tools))
                self.assertNotIn(case.answer, case.prompt)
                self.assertNotIn(case.answer, json.dumps(tools))
                seen_results = []
                for step in case.steps:
                    self.assertEqual(set(step.arguments), set(schemas[step.name]["required"]))
                    for value in step.arguments.values():
                        self.assertIsInstance(value, str)
                        self.assertTrue(
                            value in case.prompt or any(json.dumps(value) in result for result in seen_results)
                        )
                    seen_results.append(json.dumps(step.result))
                self.assertTrue(all(case.answer not in result for result in seen_results[:-1]))
                self.assertIn(case.answer, case.steps[-1].result.values())

    def test_schema_names_and_prompts_are_disjoint_from_other_splits(self):
        old_suites = (
            *tasks(),
            *holdout_tasks(),
            *dev_tasks(),
            *fresh_tasks(),
            *confirmation_tasks(),
            *refinement_dev_tasks(),
            *refinement_holdout_tasks(),
        )
        training = (*training_rows(include_identifier_examples=True), *refinement_rows(), *precision_rows())
        training_tools = [
            json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"] for row in training
        ]
        prior_names = _tool_names(case.tools or TOOLS for case in old_suites) | _tool_names(training_tools)
        prior_prompts = {case.prompt for case in old_suites} | {
            message["content"] for row in training for message in row["messages"] if message["role"] == "user"
        }

        for cases in (precision_dev_tasks(), precision_holdout_tasks()):
            names = _tool_names(case.tools or () for case in cases)
            prompts = {case.prompt for case in cases}
            self.assertTrue(names.isdisjoint(prior_names))
            self.assertTrue(prompts.isdisjoint(prior_prompts))
            prior_names.update(names)
            prior_prompts.update(prompts)

    def test_regression_suite_reuses_exact_previous_misses(self):
        previous = {case.name: case for case in refinement_holdout_tasks()}
        names = ("rk-headset-cable-1", "rk-headset-cable-3", "rk-headset-cable-4", "rk-skate-fit-2")
        self.assertEqual(precision_regression_tasks(), [previous[name] for name in names])
