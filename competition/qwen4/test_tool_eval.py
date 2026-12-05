import json
import unittest

from tool_eval import evaluate, holdout_tasks, tasks


def tool_call(name: str, arguments: dict, call_id: str) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}},
        ],
    }


class ToolEvalTest(unittest.TestCase):
    def test_cases_cover_five_workflows(self):
        cases = tasks()
        self.assertEqual(len(cases), 40)
        self.assertEqual(len({case.name for case in cases}), 40)
        self.assertEqual({len(case.steps) for case in cases}, {1, 2, 3})

    def test_holdout_has_distinct_cases(self):
        baseline, holdout = tasks(), holdout_tasks()
        self.assertEqual(len(holdout), 40)
        self.assertEqual(len({case.name for case in holdout}), 40)
        self.assertTrue({case.name for case in baseline}.isdisjoint(case.name for case in holdout))
        self.assertTrue({case.prompt for case in baseline}.isdisjoint(case.prompt for case in holdout))

    def test_passes_exact_calls_and_forwards_each_tool_result(self):
        task = next(case for case in tasks() if len(case.steps) == 3)
        index = 0

        def complete(messages):
            nonlocal index
            if index:
                self.assertEqual(messages[-1]["role"], "tool")
                self.assertEqual(messages[-1]["tool_call_id"], f"call-{index - 1}")
                self.assertEqual(json.loads(messages[-1]["content"]), task.steps[index - 1].result)
            if index == len(task.steps):
                return {"role": "assistant", "content": task.answer}
            step = task.steps[index]
            response = tool_call(step.name, step.arguments, f"call-{index}")
            index += 1
            return response

        self.assertTrue(evaluate(task, complete).task_success)

    def test_wrong_tool_arguments_are_a_failure(self):
        task = tasks()[0]
        outcome = evaluate(task, lambda messages: tool_call("read_file", {"path": "/wrong.txt"}, "call-0"))
        self.assertFalse(outcome.tool_success)
        self.assertFalse(outcome.task_success)
        self.assertEqual(outcome.matched_steps, 0)

    def test_correct_tool_with_incorrect_final_answer(self):
        task = tasks()[0]
        step = task.steps[0]
        replies = iter([tool_call(step.name, step.arguments, "call-0"), {"role": "assistant", "content": "wrong"}])
        outcome = evaluate(task, lambda messages: next(replies))
        self.assertTrue(outcome.tool_success)
        self.assertFalse(outcome.task_success)
