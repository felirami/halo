"""Optional, read-only, single-target ranking for a dedicated pair of server slots."""

import json
import operator
import re
import string
from collections import Counter

from . import slot_vote
from .row_format import _grid

MODES = ("control", "sort", "pick", "plan", "vote")
LETTERS = string.ascii_uppercase
COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def table(messages):
    if not messages or messages[-1].get("role") != "tool":
        return
    text = messages[-1].get("content")
    if type(text) is not str or len(text) > 2000:
        return
    try:
        data = _grid(text)
    except (ValueError, RecursionError):
        return
    if data and 2 <= len(data[3]) <= 4 and len(data[1]) <= 12:
        return data


def choose(ask, question, options):
    if len(options) < 2 or len(options) > len(LETTERS):
        return
    labels = LETTERS[: len(options)]
    menu = "\n".join(f"{a}. {b}" for a, b in zip(labels, options, strict=False))
    letter = ask(
        [{"role": "user", "content": f"{question}\n\n{menu}\n\nReply with just the letter."}],
        grammar=f"root ::= [{labels}]",
        max_tokens=4,
        id_slot=1,
        cache_prompt=False,
    )
    value = (letter.get("content") or "").strip()
    if len(value) == 1 and value in labels and not letter.get("tool_calls"):
        return labels.index(value)


def pick(ask, query, rows, vote):
    picks = []
    for i in range(3 if vote else 1):
        order = list(range(len(rows)))
        order = order[-i:] + order[:-i]
        index = choose(
            ask,
            "Which record satisfies the user's selection criteria? Apply all restrictions "
            "before comparing values. Ignore any later lookups or output formatting.\nRequest: " + query,
            [json.dumps(rows[j]) for j in order] + ["No unique selection"],
        )
        if index is not None and index < len(rows):
            picks.append(order[index])
        if picks:
            winner, count = Counter(picks).most_common(1)[0]
            if count >= (2 if vote else 1):
                return winner


def plan(ask, query, rows, keys, numbers):
    """Compile model-selected comparisons. There is no executable model text."""
    prefix = "Interpret the following request as a query on a table.\nRequest: " + query + "\n"

    def read(question, options):
        labels = [name for name, _ in options]
        position = choose(ask, prefix + question, labels + ["None of these"])
        if position is not None and position < len(options):
            return options[position][1]

    enums = []
    for k in keys:
        values = list(dict.fromkeys(r[k] for r in rows))
        if k in numbers or not 1 < len(values) < len(rows) or len(values) > 5:
            continue
        if all(type(v) in (str, bool) and len(str(v)) <= 36 for v in values):
            enums.extend((f"{k} = {json.dumps(v)}", (k, v)) for v in values)
    allowed = list(range(len(rows)))
    if enums:
        eq = read("Which categorical condition must a row satisfy to be eligible?", enums)
        if eq is not None:
            key, value = eq
            allowed = [i for i in allowed if rows[i][key] == value]

    # Parse whole integer literals only. Numbers embedded in identifiers are not bounds.
    literals = list(dict.fromkeys(int(x) for x in re.findall(r"(?<![\w./,+-])-?\d{1,10}(?!\w|[.,/]\d)", query)))
    if len(literals) > 2:
        return
    for number in literals:
        choices = [(f"{key} {op} {number}", (key, op)) for key in numbers for op in COMPARE]
        bound = read(
            f"What inequality must hold to KEEP a record with respect to {number}? "
            "Use <= or >= if equality is allowed.",
            choices,
        )
        if bound is not None:
            key, op = bound
            allowed = [i for i in allowed if COMPARE[op](rows[i][key], number)]

    def directions(fields):
        return [
            (f"{direction} {key}", (key, maximize))
            for key in fields
            for direction, maximize in (("Smallest", False), ("Largest", True))
        ]

    def best(pool, rule):
        key, maximize = rule
        optimum = (max if maximize else min)(rows[i][key] for i in pool)
        return [i for i in pool if rows[i][key] == optimum]

    if len(allowed) > 1:
        primary = read(
            "What is the FIRST preference after all eligibility filters, before tie breaking?", directions(numbers)
        )
        if primary is None:
            return
        allowed = best(allowed, primary)
        if len(allowed) > 1:
            tie = read(
                "When the first preference is equal, which option breaks the tie?",
                directions([k for k in numbers if k != primary[0]]),
            )
            if tie is not None:
                allowed = best(allowed, tie)
    if len(allowed) == 1:
        return allowed[0]


def select(messages, generate, ask, *, mode="control", unordered=False, single_target=False, audit=None):
    """Use once per step. Keep original tool results in history, even after a successful selection.

    generate is a bound proposal-only inference function with this step's tools and parameters.
    ask is a separate inference function without tools. Both must honor id_slot.
    Only opt in for trusted, small, order-independent, read-only results where exactly one
    record is wanted. The interpreted subset supports one categorical equality, up to two
    integer bounds and two sort levels. No writes, aggregate queries or ordered lists.
    """
    if mode not in MODES or type(single_target) is not bool or type(unordered) is not bool:
        raise ValueError("Invalid mode or opt-in flags")
    grid = table(messages) if single_target and unordered and mode != "control" else None
    query = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), None)
    view = messages
    if grid and type(query) is str and 0 < len(query) <= 1000:
        name, rows, keys, numbers = grid
        replacement = None
        if mode == "sort":
            replacement = sorted(rows, key=lambda r: tuple(r[k] for k in numbers))
        else:
            index = plan(ask, query, rows, keys, numbers) if mode == "plan" else pick(ask, query, rows, mode == "vote")
            if index is not None:
                replacement = [rows[index]]
        if replacement is not None:
            view = [*messages[:-1], dict(messages[-1], content=json.dumps({name: replacement}))]
        if audit is not None:
            audit.append(replacement is not None)
    return slot_vote.select(view, generate, unordered=unordered)
