"""Checks for the generated Halo training rows and tool-call holdouts."""

import itertools
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from tool_data import confirmation_tasks, dev_tasks, fresh_tasks, training_rows, write_training_dataset
from tool_eval import TOOLS, holdout_tasks, run, tasks


def tool_names(tools):
    return {tool["function"]["name"] for tool in tools}


class ToolDataTest(unittest.TestCase):
    def test_training_calls_conform_to_each_advertised_schema(self):
        rows = training_rows(include_identifier_examples=True)
        self.assertEqual(len(rows), 560)
        self.assertEqual(len({row["messages"][1]["content"] for row in rows}), len(rows))
        self.assertEqual({row["reasoning_effort"] for row in rows}, {"off"})
        step_counts = set()
        for row in rows:
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in row["tools"]}
            pairs = list(itertools.batched(row["messages"][2:-1], 2))
            step_counts.add(len(pairs))
            for assistant, result in pairs:
                self.assertEqual((assistant["role"], result["role"]), ("assistant", "tool"))
                (call,) = assistant["tool_calls"]
                self.assertEqual(result["tool_call_id"], call["id"])
                fn = call["function"]
                arguments = fn["arguments"]
                self.assertEqual(set(arguments), set(schemas[fn["name"]]["required"]))
                self.assertTrue(all(isinstance(value, str) for value in arguments.values()))
                self.assertIsInstance(json.loads(result["content"]), dict)
            final = row["messages"][-1]
            self.assertEqual(set(final), {"role", "content"})
            self.assertEqual(final["role"], "assistant")
            self.assertRegex(final["content"], r"^(?:REF|REG)-[0-9A-F]+$")
            self.assertIn(final["content"], row["messages"][-2]["content"])
        self.assertEqual(step_counts, {1, 2, 3})

    def test_identifier_examples_extend_original_recipe(self):
        original = training_rows()
        extended = training_rows(include_identifier_examples=True)
        self.assertEqual(len(original), 416)
        self.assertEqual(extended[: len(original)], original)
        extra = extended[len(original) :]
        self.assertEqual(len(extra), 144)
        self.assertEqual(extra, training_rows(include_identifier_examples=True)[len(original) :])
        self.assertTrue(
            set.union(*(tool_names(row["tools"]) for row in original)).isdisjoint(
                set.union(*(tool_names(row["tools"]) for row in extra))
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expanded.jsonl"
            self.assertEqual(write_training_dataset(path, include_identifier_examples=True), len(extended))
            self.assertEqual(len(path.read_text().splitlines()), len(extended))

    def test_identifier_calls_use_presented_titles_and_resolved_ids(self):
        extra = training_rows(include_identifier_examples=True)[len(training_rows()) :]
        direct_ids = []
        name_lookups = 0
        for row in extra:
            messages = row["messages"]
            prompt = messages[1]["content"]
            first_call = messages[2]["tool_calls"][0]["function"]
            self.assertTrue(all(value in prompt for value in first_call["arguments"].values()))
            if first_call["name"].startswith("fetch_") or first_call["name"].endswith("_by_id"):
                direct_ids.extend(first_call["arguments"].values())
                self.assertEqual(len(messages), 5)
            elif first_call["name"].startswith("match_") or first_call["name"].endswith("_by_title"):
                name_lookups += 1
                self.assertEqual(len(first_call["arguments"]), 2)
                self.assertTrue(any(value[-1].isdigit() for value in first_call["arguments"].values()))
                for previous_tool, assistant in itertools.batched(messages[3:-2], 2):
                    result = json.loads(previous_tool["content"])
                    resolved = assistant["tool_calls"][0]["function"]["arguments"]
                    self.assertTrue(set(resolved.values()).issubset(result.values()))
                    self.assertTrue(all(value not in prompt for value in resolved.values()))
        self.assertEqual(name_lookups, 90)
        self.assertEqual(len(direct_ids), 36)
        self.assertTrue(any(value.isdecimal() for value in direct_ids))
        self.assertTrue(any(not value.isdecimal() for value in direct_ids))

    def test_training_jsonl_round_trips_dynamic_tool_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            self.assertEqual(write_training_dataset(path, limit=8), 8)
            reloaded = [json.loads(line) for line in path.read_text().splitlines()]
        for row in reloaded:
            row["tools"] = json.loads(row["tools"])
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        self.assertEqual(reloaded, training_rows()[:8])

    def test_eval_suites_hold_out_schemas_and_prompts(self):
        train = training_rows(include_identifier_examples=True)
        reserved_tools = tool_names(TOOLS) | set.union(*(tool_names(row["tools"]) for row in train))
        reserved_prompts = {row["messages"][1]["content"] for row in train}
        reserved_prompts.update(case.prompt for case in tasks() + holdout_tasks())
        for suite, expected_size in ((dev_tasks(), 20), (fresh_tasks(), 40), (confirmation_tasks(), 40)):
            self.assertEqual(len(suite), expected_size)
            self.assertEqual(len({case.name for case in suite}), expected_size)
            self.assertEqual(len({case.answer for case in suite}), expected_size)
            self.assertEqual({len(case.steps) for case in suite}, {1, 2, 3})

            names = set.union(*(tool_names(case.tools) for case in suite))
            prompts = {case.prompt for case in suite}
            self.assertTrue(names.isdisjoint(reserved_tools))
            self.assertTrue(prompts.isdisjoint(reserved_prompts))
            self.assertEqual(len(prompts), expected_size)

            for case in suite:
                schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in case.tools}
                for step in case.steps:
                    self.assertEqual(set(step.arguments), set(schemas[step.name]["required"]))
                self.assertIn(case.answer, json.dumps(case.steps[-1].result))
            reserved_tools.update(names)
            reserved_prompts.update(prompts)

    def test_eval_sends_the_case_tools_and_exact_results(self):
        case = next(case for case in fresh_tasks() if len(case.steps) == 3)
        calls = []

        def complete(request, *, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["tools"], list(case.tools))
            self.assertEqual(body["messages"][0], {"role": "system", "content": case.system_message})
            self.assertEqual(body["tool_choice"], "auto")
            self.assertFalse(body["parallel_tool_calls"])
            index = len(calls)
            if index:
                self.assertEqual(body["messages"][-1]["tool_call_id"], f"call-{index - 1}")
                self.assertEqual(json.loads(body["messages"][-1]["content"]), case.steps[index - 1].result)
            message = {"role": "assistant", "content": case.answer}
            if index < len(case.steps):
                step = case.steps[index]
                message = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"call-{index}",
                            "type": "function",
                            "function": {"name": step.name, "arguments": json.dumps(step.arguments)},
                        },
                    ],
                }
            calls.append(message)
            return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

        with patch("tool_eval.urlopen", side_effect=complete):
            result = run("http://example.invalid", "qwen4", 42, 1, [case])
        self.assertEqual(len(calls), len(case.steps) + 1)
        self.assertEqual(result["tool_successes"], 1)
        self.assertEqual(result["task_successes"], 1)
