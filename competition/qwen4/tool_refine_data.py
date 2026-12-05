"""Generate targeted tool-use continuation rows and a separate development suite."""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Any

from tool_data import TRAINING_SYSTEM, training_rows
from tool_eval import Step, Task, tool

DEV_SYSTEM = "Check the service records with one tool call at a time. Reply with the requested code alone."
REPLAY_ROWS = 96


@dataclass(frozen=True)
class Service:
    prefix: str
    record: str
    attachment: str
    site: str
    title: str
    local_ids: bool


SERVICES = (
    Service("weave", "loom reservation", "thread ticket", "Tussock Weaving Guild", "Crossed Herringbone", True),
    Service("found", "property claim", "pickup tag", "Quayside Lost Property", "Striped Satchel", False),
    Service("jig", "jig loan", "setup card", "Linden Wood Shop", "Scarf Joint Guide", True),
    Service("barrel", "rain-barrel appointment", "handover slip", "Sorrel Water Cooperative", "Larch Basket", False),
    Service("clock", "clock repair job", "service seal", "Copper Pendulum Workshop", "Satin Dial Restoration", True),
    Service(
        "tactile", "braille transcription request", "proof card", "Thistle Access Desk", "Seaside Walking Map", False
    ),
)


def _continuation_cases() -> list[Task]:
    rng = Random(812701)
    cases = []
    for domain_index, service in enumerate(SERVICES):
        prefix, record, attachment = service.prefix, service.record, service.attachment
        lookup_name = f"{prefix}_lookup_by_label"
        entry_name = f"{prefix}_entry"
        document_name = f"{prefix}_entry_card"
        if domain_index % 2:
            lookup_name, entry_name, document_name = (
                f"match_{prefix}_entry",
                f"read_{prefix}_entry",
                f"read_{prefix}_card",
            )
        location = {"location": "Full service location"} if service.local_ids else {}
        schemas = (
            tool(
                lookup_name,
                f"Find a {record} by its printed label at a service location.",
                location="Full service location",
                label="Complete printed label",
            ),
            tool(
                entry_name, f"Read the main {record} using its entry number.", entry_number="Entry number", **location
            ),
            tool(document_name, f"Read the {attachment} by card number.", card_number="Card number", **location),
            tool(
                f"{prefix}_site_card", "Read the public information for a location.", location="Full service location"
            ),
        )
        for instance in range(6):
            number = rng.randint(120, 390)
            divider = (" - ", "-", "  ")[instance % 3]
            site = f"{service.site} {number}{divider}{('Main Desk', 'North Alcove', 'Gallery Bay')[instance % 3]}"
            title = f"{service.title}{divider}{rng.randint(50, 99)}"
            stem = f"{prefix.upper()}-{rng.randint(2300, 9300)}"
            entry_id, card_id, retired_id = f"{stem}-71", f"{stem}-17", f"{stem}-11"
            main_code, card_code = (f"RK-{i:05X}" for i in rng.sample(range(65536, 2**20), 2))
            local_args = {"location": site} if service.local_ids else {}
            index = {"label": title, "entry_number": entry_id}
            if instance % 2:
                index["current_card_number"] = card_id
            else:
                index["archived_card_number"] = retired_id
            if instance % 3 == 0:
                index["location"] = site
            lookup = Step(lookup_name, {"location": site, "label": title}, index)
            entry = Step(
                entry_name,
                {"entry_number": entry_id, **local_args},
                {
                    "entry_code": main_code,
                    "current_card_number": card_id,
                    "retired_card_number": retired_id,
                },
            )
            document = Step(document_name, {"card_number": card_id, **local_args}, {"issued_code": card_code})
            entry_prompts = (
                f"For {site!r}, the sign reads {title!r}. What code is on that {record} itself?",
                f"Which entry code belongs to the {record} labeled {title!r} at {site!r}?",
                f"I’m reconciling {title!r} with the register for {site!r}. Send the main record’s code.",
            )
            card_prompts = (
                f"At {site!r}, {title!r} is on the board. I need the code printed on its current {attachment}.",
                f"Return the issued code from the current {attachment} for the {record} labeled {title!r} at {site!r}.",
                f"The current {attachment} for {title!r} at {site!r} has an issued code. What does it say?",
            )
            references = (
                f"My paperwork for {site!r} says entry number {entry_id} and card number {card_id}.",
                f"The card number is {card_id}. On the same slip, the entry number is {entry_id} for {site!r}.",
                f"From {site!r}, I have card number {card_id} next to entry number {entry_id}.",
            )[instance % 3]
            card_steps = (lookup, document) if instance % 2 else (lookup, entry, document)
            workflows = (
                ("label-entry", rng.choice(entry_prompts), (lookup, entry), main_code),
                ("label-card", rng.choice(card_prompts), card_steps, card_code),
                ("number-entry", f"{references} What is the code on the main {record}?", (entry,), main_code),
                ("number-card", f"{references} What is the issued code on that {attachment}?", (document,), card_code),
            )
            for name, prompt, steps, answer in workflows:
                tools = tuple(rng.sample(schemas, len(schemas)))
                cases.append(Task(f"refine-{prefix}-{instance}-{name}", prompt, steps, answer, tools, TRAINING_SYSTEM))
    return cases


def _training_row(task: Task) -> dict[str, Any]:
    messages = [{"role": "system", "content": task.system_message}, {"role": "user", "content": task.prompt}]
    for index, step in enumerate(task.steps, start=1):
        call_id = f"call_{index}"
        call = {"id": call_id, "type": "function", "function": {"name": step.name, "arguments": step.arguments}}
        messages.extend(
            (
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(step.result)},
            )
        )
    messages.append({"role": "assistant", "content": task.answer})
    return {"messages": messages, "tools": list(task.tools), "reasoning_effort": "off"}


def refinement_rows() -> list[dict[str, Any]]:
    """Mix the targeted conversations with a fixed sample of the original recipe."""
    rng = Random(67214)
    rows = [_training_row(case) for case in _continuation_cases()] + rng.sample(training_rows(), REPLAY_ROWS)
    rng.shuffle(rows)
    return rows


def write_refinement_dataset(destination: Path, limit: int | None = None) -> int:
    rows = refinement_rows()
    if limit is not None and not 1 <= limit <= len(rows):
        raise ValueError(f"Expected between 1 and {len(rows)} rows, received {limit}")
    rows = rows[:limit]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as output:
        for row in rows:
            # Keep record-specific argument and schema keys out of Arrow's inferred structs.
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    function["arguments"] = json.dumps(function["arguments"])
            row["tools"] = json.dumps(row["tools"])
            output.write(json.dumps(row) + "\n")
    return len(rows)


def _umbrella_repair(number: int, code: str) -> Task:
    tools = (
        tool(
            "locate_canopy_repair",
            "Search repair intake slips by shop and canopy description.",
            repair_shop="Shop name",
            canopy_description="Description on intake slip",
        ),
        tool("read_canopy_repair", "Read an umbrella repair order by order number.", order_number="Order number"),
        tool("read_canopy_repair_receipt", "Read a repair payment receipt.", receipt_number="Receipt number"),
        tool("read_canopy_repair_quote", "Read an estimate by quote number.", quote_number="Quote number"),
    )
    shop = f"Rainsong Repair {number + 51}  Mezzanine"
    description = f"Black Folding Canopy - Duo {number + 40}"
    job, receipt = f"UC-{18600 + number}-A", f"UC-{18600 + number}-B"
    return Task(
        f"umbrella-repair-{number}",
        f"From the payment receipt for {description!r} at {shop!r}, please send the reconciliation code.",
        (
            Step(
                "locate_canopy_repair",
                {"repair_shop": shop, "canopy_description": description},
                {"order_number": job, "receipt_number": receipt, "quote_number": f"UC-{18600 + number}-C"},
            ),
            Step("read_canopy_repair_receipt", {"receipt_number": receipt}, {"reconciliation_code": code}),
        ),
        code,
        tools,
    )


def _lighthouse_signup(number: int, code: str) -> Task:
    tools = (
        tool(
            "lighthouse_reservation",
            "Read a guided tour reservation by booking reference.",
            station="Station name and visitor entrance",
            booking_ref="Booking reference",
        ),
        tool(
            "lighthouse_reservation_pass",
            "Read the access pass marked with a pass reference.",
            station="Station name and visitor entrance",
            pass_ref="Access pass reference",
        ),
        tool("lighthouse_daily_opening", "Return public opening hours.", station="Station name and visitor entrance"),
    )
    station = f"Featherpoint Light {number + 704} - Gate {number + 20}"
    booking_ref, pass_ref = f"LP-{2100 + number}", f"LP-{3100 + number}"
    prompt = f"I have booking {booking_ref} and pass {pass_ref} for {station!r}."
    if number % 2:
        prompt += " What is the code printed on the access pass?"
        step = Step("lighthouse_reservation_pass", {"station": station, "pass_ref": pass_ref}, {"access_code": code})
    else:
        prompt += " Give me the registration code on the guided tour reservation."
        step = Step(
            "lighthouse_reservation", {"station": station, "booking_ref": booking_ref}, {"registration_code": code}
        )
    return Task(f"lighthouse-signup-{number}", prompt, (step,), code, tools)


def _specimen_exchange(number: int, code: str) -> Task:
    tools = (
        tool(
            "specimen_series_at",
            "List specimen records under a displayed series name at an exchange.",
            exchange="Exchange name",
            series_name="Series name",
        ),
        tool(
            "specimen_passport",
            "Read a specimen's passport and packing sleeve references.",
            accession_mark="Accession mark",
        ),
        tool("specimen_sleeve", "Read the code recorded on a sleeve by reference.", sleeve_ref="Sleeve reference"),
        tool("specimen_shelf", "Read a collection shelf record.", shelf_ref="Shelf reference"),
    )
    exchange = f"Cinnabar Collectors Hall-{number + 43} South Wing"
    series = f"Microcline Pocket  R-{number + 12}"
    accession, sleeve = f"SC-{22032 + number}-08", f"SC-{22032 + number}-80"
    listings = [
        {"accession_mark": f"SC-{22032 + number}-18", "quality": "classified", "origin": "South Bank"},
        {"accession_mark": accession, "quality": "classified", "origin": "Horseshoe Ridge"},
        {"accession_mark": f"SC-{22032 + number}-81", "quality": "provisional", "origin": "Horseshoe Ridge"},
    ]
    return Task(
        f"specimen-exchange-{number}",
        f"At {exchange!r}, check {series!r} for the classified sample from Horseshoe Ridge. "
        "I need the packing sleeve code.",
        (
            Step("specimen_series_at", {"exchange": exchange, "series_name": series}, {"specimens": listings}),
            Step(
                "specimen_passport", {"accession_mark": accession}, {"packing_sleeve": sleeve, "shelf_ref": accession}
            ),
            Step("specimen_sleeve", {"sleeve_ref": sleeve}, {"sleeve_code": code}),
        ),
        code,
        tools,
    )


def _dance_rehearsal(number: int, code: str) -> Task:
    tools = (
        tool(
            "dance_room_schedule",
            "List rehearsal access windows for a company at a studio.",
            studio_name="Studio and room name",
            company_name="Rehearsing company",
        ),
        tool(
            "dance_room_schedule_record", "Read a schedule record by booking number.", booking_number="Booking number"
        ),
        tool(
            "dance_room_badge",
            "Read the credential linking a company with a particular room.",
            badge_ref="Badge reference",
        ),
    )
    studio = f"Shorthand Studio {number + 120} - Room C"
    company = f"Quiet Circles  Ensemble {number + 13}"
    slots = [
        {"window": "warm-up", "access_code": f"WA-{9705 + number}", "booking_number": f"DR-{4820 + number}"},
        {"window": "full run", "access_code": code, "booking_number": f"DR-{4825 + number}"},
    ]
    return Task(
        f"dance-slot-{number}",
        f"When {company!r} rehearses at {studio!r}, what is the published access code for the full run?",
        (Step("dance_room_schedule", {"studio_name": studio, "company_name": company}, {"windows": slots}),),
        code,
        tools,
    )


def refinement_dev_tasks() -> list[Task]:
    """Return an independent development set for selecting a continuation checkpoint."""
    rng = Random(7592)
    cases = []
    builders = (_umbrella_repair, _lighthouse_signup, _specimen_exchange, _dance_rehearsal)
    codes = iter(rng.sample(range(65536, 2**20), len(builders) * 6))
    for build in builders:
        for number in range(6):
            task = build(number, f"RD-{next(codes):05X}")
            tools = tuple(rng.sample(task.tools, len(task.tools)))
            cases.append(replace(task, system_message=DEV_SYSTEM, tools=tools))
    rng.shuffle(cases)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    count = write_refinement_dataset(args.output, args.limit)
    sys.stdout.write(f"Wrote {count} continuation conversations to {args.output}\n")


if __name__ == "__main__":
    main()
