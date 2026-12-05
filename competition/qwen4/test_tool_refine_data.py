"""Verify the continuation data teaches exact lookup and keeps development held out."""

import itertools
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from tool_data import confirmation_tasks, dev_tasks, fresh_tasks, training_rows
from tool_eval import TOOLS, holdout_tasks, tasks
from tool_refine_data import refinement_dev_tasks, refinement_rows, write_refinement_dataset


def schemas_for(rows):
    return {schema["function"]["name"] for row in rows for schema in row["tools"]}


def targets_for(rows):
    arguments = set()
    for row in rows:
        for message in row["messages"]:
            for call in message.get("tool_calls", []):
                arguments.update(call["function"]["arguments"].values())
    return arguments


class ToolRefineDataTest(unittest.TestCase):
    def test_reference_replay_is_deterministic_and_exact(self):
        original = {row["messages"][1]["content"]: row for row in training_rows()}
        rows = refinement_rows()
        replay = [row for row in rows if row["messages"][1]["content"] in original]
        self.assertEqual(len(rows), 240)
        self.assertEqual(rows, refinement_rows())
        self.assertEqual(len(replay), 96)
        self.assertEqual(len({row["messages"][1]["content"] for row in rows}), len(rows))
        for row in replay:
            self.assertEqual(row, original[row["messages"][1]["content"]])

    def test_counterparts_bind_full_arguments_and_select_the_right_record(self):
        extra = [row for row in refinement_rows() if row["messages"][-1]["content"].startswith("RK-")]
        self.assertEqual(len(extra), 144)
        label_paths = defaultdict(set)
        direct_paths = Counter()
        for row in extra:
            _, user, *turns, final = row["messages"]
            tool_calls = []
            for assistant, result in itertools.batched(turns, 2):
                (call,) = assistant["tool_calls"]
                self.assertEqual((assistant["role"], result["role"]), ("assistant", "tool"))
                self.assertEqual(call["id"], result["tool_call_id"])
                tool_calls.append(call["function"])

            first_call = tool_calls[0]
            first_arguments = first_call["arguments"]
            self.assertTrue(all(value in user["content"] for value in first_arguments.values()))
            if "label" in first_arguments:
                location = first_arguments["location"]
                self.assertTrue(any(char.isdigit() for char in location))
                self.assertTrue("-" in location or "  " in location)
                label_paths[(first_call["name"], first_arguments["label"], location)].add(tool_calls[-1]["name"])
            else:
                direct_paths.update(set(first_arguments) - {"location"})
                self.assertEqual(len(tool_calls), 1)

            prior_results = [json.loads(result["content"]) for result in turns[1::2]]
            for call, previous in zip(tool_calls[1:], prior_results[:-1], strict=True):
                for name, value in call["arguments"].items():
                    if name == "entry_number":
                        self.assertEqual(value, previous["entry_number"])
                    elif name == "card_number":
                        self.assertEqual(value, previous["current_card_number"])
                    else:
                        self.assertIn(value, user["content"])
            self.assertEqual(set(final), {"role", "content"})
            self.assertRegex(final["content"], r"^RK-[0-9A-F]{5}$")
            self.assertIn(final["content"], prior_results[-1].values())
        self.assertEqual(len(label_paths), 36)
        self.assertTrue(all(len(paths) == 2 for paths in label_paths.values()))
        self.assertEqual(direct_paths, {"entry_number": 36, "card_number": 36})

    def test_development_and_previous_benchmarks_use_disjoint_inputs(self):
        previous_train = training_rows(include_identifier_examples=True)
        extra = [row for row in refinement_rows() if row["messages"][-1]["content"].startswith("RK-")]
        dev = refinement_dev_tasks()
        self.assertEqual(len(dev), 24)
        self.assertEqual(len({case.prompt for case in dev}), len(dev))
        self.assertEqual({len(case.steps) for case in dev}, {1, 2, 3})

        prior_eval = tasks() + holdout_tasks() + dev_tasks() + fresh_tasks() + confirmation_tasks()
        known_names = schemas_for(previous_train) | {
            schema["function"]["name"] for case in prior_eval for schema in (case.tools or TOOLS)
        }
        known_prompts = {case.prompt for case in prior_eval}
        known_prompts.update({row["messages"][1]["content"] for row in previous_train})
        known_values = targets_for(previous_train) | {
            value for case in prior_eval for step in case.steps for value in step.arguments.values()
        }
        known_answers = {case.answer for case in prior_eval} | {
            row["messages"][-1]["content"] for row in previous_train
        }

        self.assertTrue(schemas_for(extra).isdisjoint(known_names))
        self.assertTrue(targets_for(extra).isdisjoint(known_values))
        self.assertTrue({row["messages"][1]["content"] for row in extra}.isdisjoint(known_prompts))
        self.assertTrue({row["messages"][-1]["content"] for row in extra}.isdisjoint(known_answers))

        known_names.update(schemas_for(extra))
        known_values.update(targets_for(extra))
        known_prompts.update({row["messages"][1]["content"] for row in extra})
        known_answers.update({row["messages"][-1]["content"] for row in extra})
        for case in dev:
            schemas = {schema["function"]["name"]: schema["function"]["parameters"] for schema in case.tools}
            self.assertTrue(set(schemas).isdisjoint(known_names))
            self.assertNotIn(case.prompt, known_prompts)
            self.assertNotIn(case.answer, known_answers)
            for step in case.steps:
                self.assertEqual(set(step.arguments), set(schemas[step.name]["required"]))
                self.assertTrue(set(step.arguments.values()).isdisjoint(known_values))
            self.assertIn(case.answer, json.dumps(case.steps[-1].result))

    def test_wire_format_round_trips_tool_keys_and_literal_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "continuation.jsonl"
            self.assertEqual(write_refinement_dataset(path), 240)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["tools"] = json.loads(row["tools"])
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    function["arguments"] = json.loads(function["arguments"])
        self.assertEqual(rows, refinement_rows())
