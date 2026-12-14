"""Maintain one selected record across read-only follow-up calls for the current user turn."""

import json

from . import focus, slot_vote

MODES = ("control", "plan_object", "vote_object", "plan_guide", "vote_guide", "plan_judge")
GUIDE = (
    " The selection is complete. If the requested value is in the available data, "
    "give just that value now. Otherwise follow each link in order. A link to another "
    "record of the same type can require the same lookup again with the new identifier. "
    "Keep each record's attributes separate."
)


class Lookup:
    """Create a new instance for each independent request. Pass the complete, unmodified history.

    The caller must explicitly authorize selection of a single interchangeable record.
    Callbacks perform inference only. Do not execute a tool until the response is returned.
    Only the first tool result for the current user turn is eligible.
    """

    def __init__(self, mode="control"):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.source = None
        self.row = None

    def select(self, messages, generate, ask, *, unordered=False, single_target=False, audit=None):
        if type(unordered) is not bool or type(single_target) is not bool:
            raise TypeError("Both opt-ins must be boolean")

        def ordinary():
            return slot_vote.select(messages, generate, unordered=unordered)

        if self.mode == "control" or not unordered or not single_target:
            return ordinary()
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        if not users:
            return ordinary()
        start = users[-1]
        query = messages[start].get("content")
        tools = [i for i, m in enumerate(messages) if i > start and m.get("role") == "tool"]
        if not tools or type(query) is not str or not 0 < len(query) <= 1000:
            return ordinary()
        pos = tools[0]
        prefix = messages[: pos + 1]
        grid = focus.table(prefix)
        if not grid:
            return ordinary()
        key = json.dumps(prefix, sort_keys=True)
        if self.source != key:
            if pos != len(messages) - 1:
                return ordinary()
            _, rows, fields, numbers = grid
            choice = (
                focus.plan(ask, query, rows, fields, numbers)
                if self.mode.startswith("plan_")
                else focus.pick(ask, query, rows, True)
            )
            self.source = key
            self.row = rows[choice] if choice is not None else None
            if audit is not None:
                audit.append(self.row is not None)
        if self.row is None:
            return ordinary()
        view = list(messages)
        view[pos] = dict(messages[pos], content=json.dumps(self.row))
        if self.mode.endswith(("_guide", "_judge")):
            if view[0].get("role") == "system" and type(view[0].get("content")) is str:
                view[0] = dict(view[0], content=view[0]["content"] + GUIDE)
            elif view[0].get("role") != "system":
                view.insert(0, {"role": "system", "content": GUIDE.strip()})
        if self.mode == "plan_judge" and pos == len(messages) - 1:
            decision = focus.choose(
                ask,
                "A record has been selected. Is the final requested value itself already "
                "in the selected record? A reference to another record is not its contents.\n"
                "Request: " + query + "\nRecord: " + json.dumps(self.row),
                ["Yes, return a value from this record.", "No, additional data is required."],
            )
            if decision == 0:
                return generate(view, id_slot=0, text_only=True)
        return slot_vote.select(view, generate, unordered=unordered)
