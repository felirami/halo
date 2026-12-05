"""Score tool-use reliability against a llama.cpp chat server."""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from typing import Any
from urllib.request import Request, urlopen


def tool(name: str, description: str, **parameters: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string", "description": doc} for key, doc in parameters.items()},
                "required": list(parameters),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool(
        "find_document", "Find documents by title in a project.", project="Project name", title="Exact document title"
    ),
    tool("read_file", "Read a text file from the workspace.", path="Absolute file path"),
    tool("find_issue", "Look up issues by title in a project.", project="Project name", title="Exact issue title"),
    tool("get_issue", "Read an issue and its attachments.", issue_id="Issue ID"),
    tool(
        "find_builds",
        "List deployments to an environment.",
        project="Project name",
        environment="Deployment environment",
    ),
    tool("get_build", "Read a deployment record.", build_id="Build ID"),
]
SYSTEM_MESSAGE = (
    "Use the workspace tools to verify the answer. Call one tool at a time, then return only the requested code."
)


@dataclass(frozen=True)
class Step:
    name: str
    arguments: dict[str, str]
    result: dict


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    steps: tuple[Step, ...]
    answer: str
    tools: tuple[dict, ...] | None = None
    system_message: str = SYSTEM_MESSAGE


@dataclass(frozen=True)
class Outcome:
    matched_steps: int
    tool_success: bool
    task_success: bool
    detail: str = ""


def tasks() -> list[Task]:
    tasks = []
    projects = ("atlas", "birch", "cobalt", "delta", "ember", "fjord", "grove", "harbor")
    for index, project in enumerate(projects, start=1):
        folder = f"/workspace/{project}/docs"
        direct_path = f"{folder}/QA summary.txt"
        direct_code = f"QA-{300 + index * 19}"
        tasks.append(
            Task(
                f"{project}-file",
                f"Read {direct_path} and give me the approval code listed there.",
                (Step("read_file", {"path": direct_path}, {"text": f"Approval code: {direct_code}"}),),
                direct_code,
            )
        )

        title = "Release readiness"
        latest_path = f"{folder}/release-v14.txt"
        release_code = f"READY-{700 + index * 23}"
        tasks.append(
            Task(
                f"{project}-document",
                f"Find the latest revision of '{title}' in {project}. Return its readiness code.",
                (
                    Step(
                        "find_document",
                        {"project": project, "title": title},
                        {
                            "matches": [
                                {"revision": 9, "path": f"{folder}/release-v9.txt"},
                                {"revision": 14, "path": latest_path},
                            ]
                        },
                    ),
                    Step("read_file", {"path": latest_path}, {"text": f"Readiness code: {release_code}"}),
                ),
                release_code,
            )
        )

        title = "Verify nightly export"
        issue_id = f"{project.upper()}-{40 + index * 3}"
        archived_id = f"{project.upper()}-{index}"
        issue_lookup = Step(
            "find_issue",
            {"project": project, "title": title},
            {"matches": [{"issue_id": archived_id, "status": "archived"}, {"issue_id": issue_id, "status": "open"}]},
        )
        issue_code = f"EXPORT-{540 + index * 31}"
        attachment = f"{folder}/export QA {index}.txt"
        issue = Step(
            "get_issue", {"issue_id": issue_id}, {"validation_code": issue_code, "attachment_path": attachment}
        )
        tasks.append(
            Task(
                f"{project}-issue",
                f"In {project}, find the open issue called '{title}' and return the validation code from the issue itself.",
                (issue_lookup, issue),
                issue_code,
            )
        )
        attachment_code = f"MEMO-{820 + index * 11}"
        tasks.append(
            Task(
                f"{project}-attachment",
                f"Find the open '{title}' issue in {project}, read its attached memo, and return the memo's review code.",
                (
                    issue_lookup,
                    issue,
                    Step("read_file", {"path": attachment}, {"text": f"Review code: {attachment_code}"}),
                ),
                attachment_code,
            )
        )

        build_id = f"deploy-{2100 + index * 7}"
        build_code = f"SHIP-{100 + index * 13}"
        tasks.append(
            Task(
                f"{project}-deployment",
                f"What is the verification code for the most recent successful staging deployment of {project}?",
                (
                    Step(
                        "find_builds",
                        {"project": project, "environment": "staging"},
                        {
                            "builds": [
                                {"build_id": f"deploy-{2200 + index}", "date": "2026-12-03", "status": "failed"},
                                {"build_id": f"deploy-{1900 + index}", "date": "2026-12-01", "status": "success"},
                                {"build_id": build_id, "date": "2026-12-02", "status": "success"},
                            ],
                        },
                    ),
                    Step("get_build", {"build_id": build_id}, {"verification_code": build_code}),
                ),
                build_code,
            )
        )
    return tasks


def evaluate(task: Task, complete: Callable[[list[dict]], dict]) -> Outcome:
    messages = [{"role": "system", "content": task.system_message}, {"role": "user", "content": task.prompt}]
    for index, step in enumerate(task.steps):
        response = complete(messages)
        calls = response.get("tool_calls") or []
        if len(calls) != 1:
            return Outcome(index, False, False, f"Expected one {step.name} call, received {len(calls)}")

        call = calls[0]
        function = call.get("function", {})
        name = function.get("name")
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (TypeError, ValueError):
            return Outcome(index, False, False, f"Invalid JSON arguments for {name}")
        if (name, arguments) != (step.name, step.arguments) or not call.get("id"):
            return Outcome(
                index, False, False, f"Expected {step.name} {step.arguments!r}, received {name} {arguments!r}"
            )

        messages.append(response)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(step.result)})

    final = complete(messages)
    matched = len(task.steps)
    if final.get("tool_calls"):
        return Outcome(matched, False, False, "Unexpected tool call after the last result")
    answer = (final.get("content") or "").strip()
    if answer != task.answer:
        return Outcome(matched, True, False, f"Expected {task.answer!r}, received {answer[:300]!r}")
    return Outcome(matched, True, True)


def chat_request(endpoint: str, model: str, seed: int, messages: list[dict], *, tools: Sequence[dict] = TOOLS) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": 0,
            "seed": seed,
            "max_tokens": 192,
        }
    ).encode()
    request = Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)["choices"][0]["message"]


def holdout_tasks() -> list[Task]:
    cases = []
    projects = ("juniper", "kingfisher", "lark", "marigold", "nectar", "orchid", "pine", "quartz")
    for number, project in enumerate(projects, start=1):
        folder = f"/projects/{project}/reports"
        path = f"{folder}/handover (signed).txt"
        code = f"HAND-{2000 - 17 * number}"
        cases.append(
            Task(
                f"{project}-handover",
                f"Which handover code is written in {path}?",
                (Step("read_file", {"path": path}, {"text": f"Handover {code} was signed yesterday."}),),
                code,
            )
        )

        title = "Capacity review"
        oldest = f"{folder}/capacity-review-a.md"
        code = f"CAP-{610 + 11 * number}"
        cases.append(
            Task(
                f"{project}-old-document",
                f"For {project}, look up '{title}' and return the review code from its earliest revision.",
                (
                    Step(
                        "find_document",
                        {"project": project, "title": title},
                        {
                            "matches": [
                                {"revision": 11, "path": f"{folder}/capacity-review-c.md"},
                                {"revision": 3, "path": oldest},
                            ]
                        },
                    ),
                    Step("read_file", {"path": oldest}, {"text": f"Review code is {code}."}),
                ),
                code,
            )
        )

        title = "Restore archive verification"
        issue_id = f"{project.upper()}-{180 + 7 * number}"
        lookup = Step(
            "find_issue",
            {"project": project, "title": title},
            {
                "matches": [
                    {"issue_id": issue_id, "status": "archived"},
                    {"issue_id": f"{project.upper()}-{250 + number}", "status": "open"},
                ]
            },
        )
        issue_code = f"ARCH-{910 + 29 * number}"
        memo = f"{folder}/archive note ({number}).txt"
        issue = Step("get_issue", {"issue_id": issue_id}, {"audit_code": issue_code, "attachment_path": memo})
        cases.append(
            Task(
                f"{project}-archived-issue",
                f"Find the archived '{title}' ticket for {project}. What's the audit code recorded in the ticket?",
                (lookup, issue),
                issue_code,
            )
        )
        memo_code = f"NOTE-{1110 + 23 * number}"
        cases.append(
            Task(
                f"{project}-archive-memo",
                f"Read the attachment on {project}'s archived '{title}' issue and return its sign-off code.",
                (lookup, issue, Step("read_file", {"path": memo}, {"text": f"Sign-off code is {memo_code}."})),
                memo_code,
            )
        )

        build_id = f"release-{800 + 13 * number}"
        code = f"PROD-{760 + 11 * number}"
        cases.append(
            Task(
                f"{project}-production",
                f"Return the approval code for {project}'s latest successful production deployment.",
                (
                    Step(
                        "find_builds",
                        {"project": project, "environment": "production"},
                        {
                            "builds": [
                                {"build_id": f"release-{1250 + number}", "date": "2026-11-15", "status": "failed"},
                                {"build_id": build_id, "date": "2026-11-12", "status": "success"},
                                {"build_id": f"release-{920 - number}", "date": "2026-11-04", "status": "success"},
                            ]
                        },
                    ),
                    Step("get_build", {"build_id": build_id}, {"approval_code": code}),
                ),
                code,
            )
        )
    return cases


def run(endpoint: str, model: str, seed: int, limit: int, cases: list[Task] | None = None) -> dict[str, Any]:
    cases = tasks() if cases is None else cases
    if not 1 <= limit <= len(cases):
        raise ValueError(f"Expected between 1 and {len(cases)} tasks, received {limit}")
    results = []
    for task in cases[:limit]:
        complete = partial(chat_request, endpoint, model, seed, tools=TOOLS if task.tools is None else task.tools)
        started = time.perf_counter()
        outcome = evaluate(task, complete)
        results.append({"task": task.name, **asdict(outcome), "seconds": time.perf_counter() - started})
    return {
        "model": model,
        "seed": seed,
        "tasks": len(results),
        "tool_successes": sum(result["tool_success"] for result in results),
        "task_successes": sum(result["task_success"] for result in results),
        "seconds": sum(result["seconds"] for result in results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(run(args.server, args.model, args.seed, args.limit), indent=2) + "\n")


if __name__ == "__main__":
    main()
