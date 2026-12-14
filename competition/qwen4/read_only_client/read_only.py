"""Two-slot request helper for a caller-owned, read-only conversation.

Requires focus.py, continuation.py and the sibling slot_vote.py, consensus.py and
row_format.py on the import path. Does not execute tools or make network calls.
"""

from .continuation import Lookup


class Session:
    """Use a fresh instance for each independent user request and a private pair of slots.

    The supplied infer function accepts (messages, **generation_parameters) and
    returns an OpenAI-compatible assistant message. Never execute a tool in infer.
    Caller owns history, permissions, response validation and any actual lookups.
    """

    def __init__(self, infer, *, unordered=False, single_target=False, enhanced=False):
        if any(type(b) is not bool for b in (unordered, single_target, enhanced)):
            raise TypeError("Opt-ins must be boolean")
        if enhanced and not (unordered and single_target):
            raise ValueError("An unordered service and a single target must both be confirmed")
        self._infer = infer
        self._lookup = Lookup("vote_guide" if enhanced else "control")
        self._unordered = unordered
        self._single = single_target
        self._first = True

    def step(self, messages, tools):
        def send(view, **kw):
            return self._infer(view, model="qwen4", temperature=0, seed=42, **kw)

        def generate(view, *, id_slot):
            reset = {"cache_prompt": False} if self._first else {}
            return send(
                view,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=False,
                id_slot=id_slot,
                max_tokens=192,
                **reset,
            )

        answer = self._lookup.select(messages, generate, send, unordered=self._unordered, single_target=self._single)
        self._first = False
        return answer
