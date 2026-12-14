"""Opt in only for tools that provide an unordered collection of independent records.

The model can consider different presentation orders. An additional proposal is
never sent to a real tool. Only the single unmodified selected response is used.
"""

import json

from .row_format import _grid, _unique


def signature(response):
    """Require an exact, single proposed action. No text answers participate."""
    calls = response.get("tool_calls") or []
    if len(calls) != 1 or not isinstance(calls[0], dict) or not calls[0].get("id"):
        return None
    fn = calls[0].get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        return None
    try:
        args = json.loads(fn["arguments"], object_pairs_hook=_unique)
        if not isinstance(args, dict):
            return None
        return fn["name"], json.dumps(args, sort_keys=True, allow_nan=False)
    except (KeyError, TypeError, ValueError, RecursionError):
        return None


def views(messages, mode):
    if mode not in ("plain", "mirror", "vote"):
        raise ValueError(mode)
    if mode == "plain" or not messages or messages[-1].get("role") != "tool":
        return None
    last = messages[-1]
    content = last.get("content")
    if type(content) is not str or len(content) > 16384:
        return None
    try:
        grid = _grid(content)
    except (ValueError, RecursionError):
        return None
    if not grid:
        return None
    name, rows, _, _ = grid

    def replace(text):
        return [*messages[:-1], dict(last, content=text)]

    def render(records):
        return json.dumps({name: records})

    if mode == "mirror":
        if len(content) > 2800:
            return None
        return [replace(content + "\nSame records in reverse order:\n" + render(rows[::-1]))]
    # Cyclic shifts spread a possible last-position bias across different records.
    return [replace(render(rows[-i:] + rows[:-i])) for i in (1, 2)]


def decide(messages, mode, generate, *, unordered=False):
    """Generate one response for this step. Default to original if order matters."""
    variants = views(messages, mode) if unordered else None
    if not variants:
        return generate(messages)
    if mode == "mirror":
        return generate(variants[0])
    first = generate(messages)
    a = signature(first)
    if a is None:
        return first
    second = generate(variants[0])
    b = signature(second)
    if b is None or b == a:
        return first
    third = generate(variants[1])
    return second if b == signature(third) else first
