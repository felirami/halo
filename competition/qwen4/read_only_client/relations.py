"""Explicit caller-supplied reference types, as documentation or as an extra output field."""

import json

from .row_format import _unique


def describe(tools, contracts):
    """Return a new tool list. No tool name or argument schema changes."""
    result = []
    available = {item["function"]["name"]: item["function"]["parameters"]["properties"] for item in tools}
    for item in tools:
        f = item["function"]
        links = contracts.get(f["name"], {})
        notes = []
        for field, (target, parameter) in links.items():
            if target not in available or parameter not in available[target]:
                raise ValueError("Unknown link target")
            notes.append(f"The returned {field} is a reference for {target}, passed as {parameter}.")
        if notes:
            f = dict(f, description=f["description"] + " " + " ".join(notes))
            item = dict(item, function=f)
        result.append(item)
    return result


def annotate(messages, contracts):
    """Add static type labels to returned reference fields, leaving originals intact."""
    functions = {}
    result = []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if call.get("id"):
                    functions[call["id"]] = (call.get("function") or {}).get("name")
        if message.get("role") == "tool":
            key = functions.get(message.get("tool_call_id"))
            links = contracts.get(key, {})
            text = message.get("content")
            if links and type(text) is str and len(text) <= 2000:
                try:
                    obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)
                except (ValueError, RecursionError):
                    obj = None
                if type(obj) is dict and "_references" not in obj:
                    hints = {
                        field: {"tool": name, "argument": arg}
                        for field, (name, arg) in links.items()
                        if type(obj.get(field)) is str
                    }
                    if hints:
                        message = dict(message, content=json.dumps(dict(obj, _references=hints)))
        result.append(message)
    return result


def _invalid(value):
    raise ValueError(value)
