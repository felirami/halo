"""Opt-in, isolated proposal checking for a dedicated pair of llama.cpp slots."""

from .consensus import decide


def select(messages, generate, *, unordered=False, main_slot=0, proposal_slot=1):
    """Return a single original assistant message.

    generate(messages, id_slot=...) must run inference only, without modifying
    its input, executing actions or appending to the stored conversation.
    Pass unordered=True only for interchangeable row orders. Reserve both slots
    for the session and verify that the server respects id_slot before use.
    """
    if type(unordered) is not bool:
        raise TypeError("unordered must be a boolean")
    if any(type(x) is not int or x < 0 for x in (main_slot, proposal_slot)) or main_slot == proposal_slot:
        raise ValueError("Two distinct, non-negative server slot IDs are required")

    def propose(view):
        # decide hands through the original list for the main proposal.
        slot = main_slot if view is messages else proposal_slot
        return generate(view, id_slot=slot)

    return decide(messages, "vote", propose, unordered=unordered)
