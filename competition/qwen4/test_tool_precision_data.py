"""Check literal argument preservation, competing endpoints, and deterministic replay."""

import itertools
import json
import re
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from tool_data import training_rows
from tool_precision_data import precision_rows, write_precision_dataset
from tool_refine_data import refinement_rows


def _schema_names(rows):
    return {schema["function"]["name"] for row in rows for schema in row["tools"]}


class ToolPrecisionDataTest(unittest.TestCase):
    def test_replay_is_exact_and_new_workflows_use_disjoint_schemas(self):
        old_rows = refinement_rows()
        old_by_prompt = {row["messages"][1]["content"]: row for row in old_rows}
        rows = precision_rows()
        prompts = [row["messages"][1]["content"] for row in rows]
        self.assertEqual(len(rows), 560)
        self.assertEqual(len(set(prompts)), len(rows))
        self.assertEqual(rows, precision_rows())
        self.assertEqual(sum(prompt in old_by_prompt for prompt in prompts), 140)
        for prompt, row in zip(prompts, rows, strict=True):
            if prompt in old_by_prompt:
                self.assertEqual(row, old_by_prompt[prompt])

        new = [row for row in rows if row["messages"][1]["content"] not in old_by_prompt]
        self.assertEqual(len(new), 420)
        earlier_training = old_rows + training_rows(include_identifier_examples=True)
        self.assertTrue(_schema_names(new).isdisjoint(_schema_names(earlier_training)))
        self.assertTrue(
            {row["messages"][1]["content"] for row in new}.isdisjoint(
                row["messages"][1]["content"] for row in earlier_training
            )
        )

    def test_lookup_arguments_preserve_delimiters_from_user_and_tool_results(self):
        rows = [row for row in precision_rows() if row["messages"][-1]["content"].startswith("PX-")]
        arguments_by_source = defaultdict(list)
        routed_locations = []
        call_counts = Counter()
        for row in rows:
            _, user, *turns, final = row["messages"]
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in row["tools"]}
            pairs = list(itertools.batched(turns, 2))
            call_counts[len(pairs)] += 1
            previous = {}
            observed_values = set()
            for assistant, result in pairs:
                (call,) = assistant["tool_calls"]
                self.assertEqual((assistant["role"], result["role"]), ("assistant", "tool"))
                self.assertEqual(call["id"], result["tool_call_id"])
                function = call["function"]
                arguments = function["arguments"]
                self.assertEqual(set(arguments), set(schemas[function["name"]]["required"]))
                self.assertTrue(
                    all(value in user["content"] or value in observed_values for value in arguments.values())
                )
                if previous.get("work_label"):
                    self.assertEqual(set(arguments.values()), {previous["work_label"], previous["destination"]})
                    self.assertNotIn(previous["work_label"], user["content"])
                    arguments_by_source["tool"].append(previous["work_label"])
                    routed_locations.append(previous["destination"])
                elif not previous:
                    arguments_by_source["user"].extend(arguments.values())
                if "entry_id" in arguments and previous:
                    self.assertEqual(arguments["entry_id"], previous["entry_id"])
                if "certificate_id" in arguments and previous:
                    self.assertEqual(arguments["certificate_id"], previous["issued_certificate_id"])
                previous = json.loads(result["content"])
                observed_values.update(previous.values())
            self.assertEqual(set(final), {"role", "content"})
            self.assertIn(final["content"], previous.values())

        self.assertEqual(call_counts, {1: 168, 2: 120, 3: 132})
        self.assertEqual(len(arguments_by_source["tool"]), 84)
        self.assertEqual(sum(location.endswith(" (04)") for location in routed_locations), 12)
        for values in arguments_by_source.values():
            for delimiter in ("(", "/", " v", " rev. ", "  "):
                self.assertTrue(any(delimiter in value for value in values), delimiter)
            self.assertTrue(any(re.fullmatch(r"00\d{3} \d{2}", value) for value in values))
            families = {
                match.group(1)
                for value in values
                if (match := re.search(r" / ([A-Za-z]+) [A-Za-z]+ K\d{3}-\d{2}B$", value))
            }
            self.assertEqual(families, {"Batch", "Series", "Family"})

    def test_both_requested_endpoints_are_attested_for_each_competing_id_pair(self):
        paired_ids = defaultdict(dict)
        for row in precision_rows():
            messages = row["messages"]
            if len(messages) != 5 or not messages[-1]["content"].startswith("PX-"):
                continue
            prompt = messages[1]["content"]
            references = tuple(sorted(re.findall(r"PR\d+-\d+-\d+", prompt)))
            function = messages[2]["tool_calls"][0]["function"]
            key = "entry_id" if "entry_id" in function["arguments"] else "certificate_id"
            self.assertGreaterEqual(len(references), 2)
            self.assertIn(function["arguments"][key], references)
            paired_ids[references][key] = function["arguments"][key]
        self.assertEqual(len(paired_ids), 84)
        for arguments in paired_ids.values():
            self.assertEqual(set(arguments), {"entry_id", "certificate_id"})
            self.assertNotEqual(arguments["entry_id"], arguments["certificate_id"])
        for key in ("entry_id", "certificate_id"):
            self.assertGreaterEqual(len({pair[key].rsplit("-", 1)[1] for pair in paired_ids.values()}), 6)

    def test_serialization_round_trips_and_limit_keeps_the_same_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            sample = Path(directory) / "sample.jsonl"
            self.assertEqual(write_precision_dataset(path), 560)
            self.assertEqual(write_precision_dataset(sample, limit=9), 9)
            lines = path.read_text().splitlines()
            self.assertEqual(sample.read_text().splitlines(), lines[:9])
        rows = [json.loads(line) for line in lines]
        for row in rows:
            row["tools"] = json.loads(row["tools"])
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    function["arguments"] = json.loads(function["arguments"])
        self.assertEqual(rows, precision_rows())
