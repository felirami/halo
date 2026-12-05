"""Generate synthetic conversations for tool-use SFT and held-out evaluation."""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Any

from tool_eval import Step, Task, tool

TRAINING_SYSTEM = "Verify the answer with the provided tools. Call one tool at a time and reply with the code alone."


@dataclass(frozen=True)
class TrainingDomain:
    record: str
    attachment: str
    register: str
    scope_key: str
    record_key: str
    attachment_key: str

    def tools(self) -> tuple[dict, ...]:
        return (
            tool(
                f"search_{self.record}",
                f"List matching {self.record} entries by their displayed caption within a {self.register}.",
                **{self.scope_key: f"Exact {self.register} name", "caption": f"Displayed {self.record} caption"},
            ),
            tool(
                f"inspect_{self.record}",
                f"Read a specific {self.record}, including its code and any linked {self.attachment}.",
                **{self.record_key: f"Exact {self.record} identifier"},
            ),
            tool(
                f"open_{self.attachment}",
                f"Get the code stored in a linked {self.attachment}.",
                **{self.attachment_key: f"Exact {self.attachment} handle"},
            ),
            tool(
                f"lookup_{self.attachment}",
                f"Look up a standalone {self.attachment} by its printed title. Linked copies are not indexed here.",
                title=f"Printed {self.attachment} title",
            ),
            tool(
                f"read_{self.register}",
                f"Read the registration code for a {self.register}. This does not read individual {self.record} entries.",
                **{self.scope_key: f"Exact {self.register} name"},
            ),
        )


TRAINING_DOMAINS = (
    TrainingDomain("reel", "frame_log", "screening", "screening_name", "reel_ref", "log_handle"),
    TrainingDomain("garment", "swatch_card", "collection", "collection_title", "garment_tag", "card_ref"),
    TrainingDomain("planter", "care_sheet", "conservatory", "house_label", "plot_number", "sheet_token"),
    TrainingDomain("crate", "packing_slip", "pantry", "pantry_name", "inventory_mark", "slip_key"),
    TrainingDomain("fresco", "condition_note", "gallery", "gallery_code", "fresco_number", "note_id"),
    TrainingDomain("ballot", "tally_memo", "book_club", "circle_name", "ballot_mark", "memo_entry"),
    TrainingDomain("locomotive", "repair_card", "depot", "depot_name", "asset_number", "repair_ref"),
    TrainingDomain("kiln_batch", "glaze_log", "atelier", "atelier_label", "batch_ref", "log_number"),
)
CAPTION_WORDS = ("Carmine", "Saltwind", "Tallow", "Aster", "Foxglove", "Pike", "Sandstone", "Linen", "Cinder")


@dataclass(frozen=True)
class IdentifierDomain:
    record: str
    attachment: str
    scope: str
    scope_key: str
    label_key: str
    record_key: str
    attachment_key: str
    label_stem: str
    scope_name: str


IDENTIFIER_DOMAINS = (
    IdentifierDomain(
        "adoption profile",
        "placement note",
        "foster center",
        "center",
        "profile_label",
        "adoption_id",
        "placement_ref",
        "Beagle Welcome",
        "Seabrook Animal Haven",
    ),
    IdentifierDomain(
        "bus timetable",
        "route bulletin",
        "transit office",
        "office_name",
        "display_title",
        "schedule_key",
        "bulletin_number",
        "School Circle",
        "Jade Transit Hub",
    ),
    IdentifierDomain(
        "bread formula",
        "tasting card",
        "test kitchen",
        "kitchen",
        "formula_name",
        "formula_id",
        "tasting_key",
        "Pumpernickel Series",
        "Hazel Mill Kitchen",
    ),
    IdentifierDomain(
        "lift checklist",
        "service sticker",
        "housing cooperative",
        "cooperative",
        "checklist_caption",
        "checklist_ref",
        "sticker_tag",
        "West Landing Quarterly",
        "Nettle House Cooperative",
    ),
    IdentifierDomain(
        "conversation course",
        "attendance slip",
        "language exchange",
        "exchange_name",
        "session_title",
        "course_id",
        "slip_reference",
        "Street French",
        "Tern Neighbourhood Exchange",
    ),
    IdentifierDomain(
        "broadcast slot",
        "aircheck slip",
        "community station",
        "station",
        "programme_label",
        "slot_key",
        "aircheck_id",
        "Morning Folk",
        "Beech Radio Hall",
    ),
)


def _training_tasks() -> list[Task]:
    rng = Random(1748)
    tasks = []
    for domain in TRAINING_DOMAINS:
        record, attachment = domain.record.replace("_", " "), domain.attachment.replace("_", " ")
        register = domain.register.replace("_", " ")
        for index in range(13):
            slug = f"{domain.record}-{index + 1}"
            caption = f"{rng.choice(CAPTION_WORDS)} {rng.randint(40, 98)}"
            scope = f"{rng.choice(CAPTION_WORDS)} {rng.randint(101, 299)}"
            record_id, wrong_id = (f"{domain.record[:2].upper()}-{rng.randint(1000, 9999)}" for _ in range(2))
            if wrong_id == record_id:
                wrong_id += "-B"
            attachment_id = f"{domain.attachment[:2].upper()}-L{rng.randint(700, 3999)}"
            codes = rng.sample(range(10000, 99999), 4)
            record_code, linked_code, register_code, standalone_code = (f"REF-{code:X}" for code in codes)
            tools = tuple(rng.sample(domain.tools(), 5))

            choice = ("approved", "final", "signed")[index % 3]
            entries = [
                {domain.record_key: wrong_id, "state": "draft", "caption": caption},
                {domain.record_key: record_id, "state": choice, "caption": caption},
            ]
            rng.shuffle(entries)
            lookup = Step(
                f"search_{domain.record}", {domain.scope_key: scope, "caption": caption}, {"entries": entries}
            )
            inspect = Step(
                f"inspect_{domain.record}",
                {domain.record_key: record_id},
                {
                    "reference_code": record_code,
                    domain.attachment_key: attachment_id,
                    "draft_code": f"DRAFT-{rng.randint(200, 999)}",
                },
            )
            linked = Step(
                f"open_{domain.attachment}",
                {domain.attachment_key: attachment_id},
                {"text": f"Verified code {linked_code} is on the linked {attachment}."},
            )
            registry = Step(f"read_{domain.register}", {domain.scope_key: scope}, {"registration_code": register_code})
            standalone = Step(f"lookup_{domain.attachment}", {"title": caption}, {"print_code": standalone_code})
            direct_prompts = (
                f"I need the reference code for {record} {record_id}. The tag {wrong_id} belongs to a different entry.",
                f"What's the code on {record} {record_id} itself? I only need what is on the entry.",
                f"{record_id} is the {record} I mean. Give me its reference code.",
            )
            record_prompts = (
                f"For {register} {scope}, give me the {choice} '{caption}' {record}'s reference code.",
                f"Find '{caption}' in {scope} and select the {choice} {record}. I need the code on that {record}.",
                f"Which reference code is on the {choice} {record} titled '{caption}'? Use {register} {scope}.",
            )
            linked_prompts = (
                f"Look up the {choice} '{caption}' {record} in {scope}. What code is in its linked {attachment}?",
                f"I need the code written on the {attachment} attached to the {choice} {record} "
                f"'{caption}' in {register} {scope}.",
                f"Read the linked {attachment} for the {choice} {record} '{caption}' in {scope} and send its code.",
            )
            separate = (
                f"Which registration code belongs to {register} {scope} itself?",
                (registry,),
                register_code,
            )
            if index % 2:
                separate = (
                    f"I need the print code on the standalone {attachment} called '{caption}'.",
                    (standalone,),
                    standalone_code,
                )
            workflow = (
                ("direct", rng.choice(direct_prompts), (inspect,), record_code),
                ("record", rng.choice(record_prompts), (lookup, inspect), record_code),
                ("linked", rng.choice(linked_prompts), (lookup, inspect, linked), linked_code),
                ("separate", *separate),
            )
            tasks.extend(
                Task(f"train-{slug}-{name}", prompt, steps, answer, tools, TRAINING_SYSTEM)
                for name, prompt, steps, answer in workflow
            )
    rng.shuffle(tasks)
    return tasks


def _identifier_tasks() -> list[Task]:
    rng = Random(70653)
    tasks = []
    for domain_index, domain in enumerate(IDENTIFIER_DOMAINS):
        record, attachment, scope = domain.record, domain.attachment, domain.scope
        record_slug, attachment_slug = record.replace(" ", "_"), attachment.replace(" ", "_")
        names = (f"match_{record_slug}_label", f"fetch_{record_slug}", f"view_{attachment_slug}")
        if domain_index % 2:
            names = (f"{record_slug}_by_title", f"{record_slug}_by_id", f"{attachment_slug}_contents")
        lookup_name, detail_name, linked_name = names
        schemas = (
            tool(
                lookup_name,
                f"Resolve the stored record ID from the exact displayed {record} title at a specific {scope}.",
                **{domain.scope_key: f"{scope.capitalize()} name", domain.label_key: "Full displayed title"},
            ),
            tool(
                detail_name,
                f"Get the code and attachment reference for one {record} by its stored record ID.",
                **{domain.record_key: "Stored record ID"},
            ),
            tool(
                linked_name,
                f"Read a particular {attachment} using its document reference.",
                **{domain.attachment_key: "Document reference"},
            ),
            tool(
                f"catalog_{attachment_slug}",
                f"Find a blank {attachment} template using its printed form label.",
                **{domain.label_key: "Blank form label"},
            ),
        )
        for index in range(6):
            site = f"{domain.scope_name} {('North', 'South', 'Annex')[index % 3]}"
            label_number = rng.randint(21, 98)
            stem = domain.label_stem
            label = (
                f"{stem} {label_number}",
                f"{stem} B-{label_number}",
                f"{stem} 0{label_number}",
                f"{stem}-{label_number}",
                f"Series {index}: {stem} {label_number}",
                f"{stem} 3/{label_number}",
            )[index]
            record_id = str(rng.randint(100000, 599999))
            if index % 2:
                record_id = f"{record_slug[:2].upper()}-{record_id}"
            attachment_id = f"LD-{rng.randint(21000, 98999)}"
            record_code, linked_code, index_code = (f"REG-{value:X}" for value in rng.sample(range(10000, 99999), 3))
            tools = tuple(rng.sample(schemas, len(schemas)))
            lookup = Step(
                lookup_name,
                {domain.scope_key: site, domain.label_key: label},
                {"display_title": label, domain.record_key: record_id, "index_code": index_code},
            )
            detail = Step(
                detail_name,
                {domain.record_key: record_id},
                {"registry_code": record_code, domain.attachment_key: attachment_id},
            )
            linked = Step(linked_name, {domain.attachment_key: attachment_id}, {"stamp_code": linked_code})
            lookup_prompts = (
                f"Over at {site}, the card reads {label!r}. What's the registry code for that {record}?",
                f"Which registry code was assigned to the {record} named {label!r} at {site}?",
                f"Registry code needed. The {scope} is {site} and the displayed {record} title is {label!r}.",
            )
            attachment_prompts = (
                f"I only have the display title {label!r} from {site}. I need its {attachment} stamp code.",
                f"The stamp code on the {attachment} is what I'm after for {label!r} at {site}.",
                f"For {site}'s {label!r} entry, what's the stamp code on the associated {attachment}?",
            )
            direct_prompts = (
                f"The stored record ID on {label!r} is {record_id}. Please get that {record}'s registry code.",
                f"Registry code for {record} ID {record_id}, please. Its public name shows {label!r}.",
                f"{label!r} is the display name. Use my {record} ID {record_id} and give me the registry code.",
            )
            short = (
                f"What's the index code for the exact display title {label!r} at {site}?",
                (lookup,),
                index_code,
            )
            if index % 2:
                short = (
                    f"I already have the {attachment} reference {attachment_id} for {label!r}. What is its stamp code?",
                    (linked,),
                    linked_code,
                )
            workflows = (
                ("title", rng.choice(lookup_prompts), (lookup, detail), record_code),
                ("linked", rng.choice(attachment_prompts), (lookup, detail, linked), linked_code),
                ("direct", rng.choice(direct_prompts), (detail,), record_code),
                ("short", *short),
            )
            tasks.extend(
                Task(f"train-id-{record_slug}-{index}-{name}", prompt, steps, answer, tools, TRAINING_SYSTEM)
                for name, prompt, steps, answer in workflows
            )
    rng.shuffle(tasks)
    return tasks


def training_rows(*, include_identifier_examples: bool = False) -> list[dict[str, Any]]:
    """Return ordered SFT rows with one assistant call for each tool result."""
    tasks = _training_tasks()
    if include_identifier_examples:
        tasks.extend(_identifier_tasks())
    rows = []
    for case in tasks:
        messages = [{"role": "system", "content": case.system_message}, {"role": "user", "content": case.prompt}]
        for index, step in enumerate(case.steps, start=1):
            call_id = f"call_{index}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": step.name, "arguments": step.arguments},
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(step.result)})
        messages.append({"role": "assistant", "content": case.answer})
        rows.append({"messages": messages, "tools": list(case.tools), "reasoning_effort": "off"})
    return rows


def write_training_dataset(
    destination: Path, limit: int | None = None, *, include_identifier_examples: bool = False
) -> int:
    """Write Halo JSONL while preserving varying tool-schema and argument keys through Arrow."""
    rows = training_rows(include_identifier_examples=include_identifier_examples)
    if limit is not None and not 1 <= limit <= len(rows):
        raise ValueError(f"Expected between 1 and {len(rows)} rows, received {limit}")
    rows = rows[:limit]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as output:
        for row in rows:
            # Arrow pads heterogeneous nested dictionaries with null keys. Halo parses these columns at render time.
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    function["arguments"] = json.dumps(function["arguments"])
            row["tools"] = json.dumps(row["tools"])
            output.write(json.dumps(row) + "\n")
    return len(rows)


def _boat_label(number: int, code: str) -> Task:
    tools = (
        tool(
            "fetch_hull_label",
            "Read a vessel's hull label in the specified boatyard.",
            yard="Boatyard",
            hull="Hull ID",
        ),
        tool("fetch_slip_label", "Read the label on a mooring slip.", slip_number="Mooring slip"),
        tool("find_yard_contacts", "List contact cards for the boatyard.", yard="Boatyard"),
    )
    yard, hull = f"Channel Basin {number + 14}", f"WB-{613 + number * 7}"
    return Task(
        f"boat-label-{number}",
        f"At {yard}, what's the registry code printed on hull {hull}? Some paperwork has slip SL-{990 + number}.",
        (Step("fetch_hull_label", {"yard": yard, "hull": hull}, {"registry_code": code}),),
        code,
        tools,
    )


def _restoration_dose(number: int, code: str) -> Task:
    tools = (
        tool("browse_treatment_trials", "List river trials for a named treatment segment.", segment="Segment name"),
        tool("retrieve_trial_dose", "Retrieve a formulation code from a specific trial.", trial_key="Trial key"),
        tool("inventory_filter_doses", "List formulations in a storage cabinet.", cabinet="Cabinet identifier"),
    )
    segment, key = f"Mulberry Reach {number + 2}", f"TR-{3103 + number * 5}"
    trials = [
        {"trial_key": f"TR-{4103 + number}", "days": 14, "outcome": "on hold"},
        {"trial_key": key, "days": 9, "outcome": "approved"},
        {"trial_key": f"TR-{1403 + number}", "days": 5, "outcome": "approved"},
    ]
    return Task(
        f"dose-{number}",
        f"Which formulation code did the longest approved treatment trial use on {segment}?",
        (
            Step("browse_treatment_trials", {"segment": segment}, {"trials": trials}),
            Step("retrieve_trial_dose", {"trial_key": key}, {"formulation_code": code}),
        ),
        code,
        tools,
    )


def _chess_round(number: int, code: str) -> Task:
    tools = (
        tool("chess_round_schedule", "List game slots for a club and round.", venue="Club", round_name="Round label"),
        tool("chess_player_badge", "Read the badge issued to a player.", player_handle="Player handle"),
        tool("chess_venue_pass", "Look up the club's entrance pass.", venue="Club"),
    )
    club, round_name = f"Elm Table {number}", f"Sunday {number + 5}"
    slots = [
        {"side": "black", "table": 2, "setup_code": f"CB-{960 + number}"},
        {"side": "white", "table": 2, "setup_code": code},
        {"side": "white", "table": 1, "setup_code": f"CB-{970 + number}"},
    ]
    return Task(
        f"chess-round-{number}",
        f"What is the setup code for the white side at table 2 in the {round_name} round at {club}?",
        (Step("chess_round_schedule", {"venue": club, "round_name": round_name}, {"slots": slots}),),
        code,
        tools,
    )


def _print_plate(number: int, code: str) -> Task:
    tools = (
        tool(
            "lookup_press_job",
            "Resolve the job number for a title and a print location.",
            press="Press",
            title="Title",
        ),
        tool(
            "engraving_plate_reference",
            "Look up a job's plate references by ink color.",
            job_number="Press job number",
        ),
        tool("read_plate_imprint", "Read the stamp from a plate reference.", plate_reference="Plate reference"),
        tool("read_proof_imprint", "Read a paper proof stamp by proof number.", proof_number="Proof number"),
    )
    press, title, job_id = f"Oriole Press {number}", f"Morning Edition {12 + number}", f"P-{510 + number * 4}"
    plate_ref = f"PL-{2218 + number}"
    return Task(
        f"print-plate-{number}",
        f"At {press}, {title} uses two engraving plates. Please return the green plate's stamp from the plate itself.",
        (
            Step("lookup_press_job", {"press": press, "title": title}, {"job_number": job_id}),
            Step(
                "engraving_plate_reference",
                {"job_number": job_id},
                {"ochre": f"PL-{2335 + number}", "green": plate_ref, "proof_number": f"PR-{520 + number}"},
            ),
            Step("read_plate_imprint", {"plate_reference": plate_ref}, {"stamp": code}),
        ),
        code,
        tools,
    )


def _planetarium_card(number: int, code: str) -> Task:
    tools = (
        tool(
            "retrieve_orientation_card",
            "Read an instrument orientation card at a planetarium.",
            room="Exact room name",
            instrument="Instrument tag",
        ),
        tool("retrieve_dome_admission", "Read the spectator admission code for a room.", room="Exact room name"),
        tool("find_optics_service_record", "Find service records for an instrument.", asset_tag="Asset tag"),
        tool("browse_visitor_guides", "List visitor guides by exhibit name.", exhibit="Exhibit title"),
    )
    room, instrument = f"Perseid Chamber {82 + number}", f"OR-{5026 + number * 3}"
    return Task(
        f"dome-card-{number}",
        f"I'm checking instrument {instrument} in {room}. Which code appears on its orientation card?",
        (Step("retrieve_orientation_card", {"room": room, "instrument": instrument}, {"orientation_code": code}),),
        code,
        tools,
    )


def _trail_survey(number: int, code: str) -> Task:
    tools = (
        tool(
            "enumerate_path_surveys",
            "List measured paths for a trail in a park.",
            park_name="Park",
            trail_name="Trail",
        ),
        tool("resolve_survey_post", "Read the inspection code from a particular post.", post_pin="Survey post PIN"),
        tool("lookup_trail_posters", "Find trail poster artwork.", trail_name="Trail name"),
        tool("resolve_park_permit", "Read a park entry permit record.", permit_number="Park permit ID"),
    )
    park, trail, pin = f"Coppermoss Park {number + 1}", f"Hemlock Loop {number * 2 + 21}", f"PS-{8019 + number}"
    surveys = [
        {"surface": "paved", "length_m": 970 + number, "post_pin": f"PS-{8600 + number}"},
        {"surface": "gravel", "length_m": 550 + number, "post_pin": f"PS-{8800 + number}"},
        {"surface": "gravel", "length_m": 710 + number, "post_pin": pin},
    ]
    return Task(
        f"survey-post-{number}",
        f"Use the measured routes for {trail} in {park}. Find the longest gravel route and give its post inspection code.",
        (
            Step("enumerate_path_surveys", {"park_name": park, "trail_name": trail}, {"routes": surveys}),
            Step("resolve_survey_post", {"post_pin": pin}, {"inspection_code": code}),
        ),
        code,
        tools,
    )


def _market_gate(number: int, code: str) -> Task:
    tools = (
        tool(
            "read_gate_windows", "List operating windows and gate codes on a market day.", market="Market", day="Date"
        ),
        tool("identify_vendor_badge", "Read a vendor badge by its ID.", vendor_id="Vendor badge ID"),
        tool("market_directory", "Read the permanent market directory.", market="Market"),
        tool("read_entry_map", "Read a map page for an entrance.", entrance="Entrance letter"),
    )
    market, day = f"Daylily Exchange {12 + number}", f"2027-03-{number + 3:02}"
    windows = [
        {"entrance": "East", "opens": "18:30", "gate_code": f"G-{346 + number}"},
        {"entrance": "North", "opens": "18:30", "gate_code": code},
        {"entrance": "North", "opens": "09:00", "gate_code": f"G-{915 + number}"},
    ]
    return Task(
        f"market-gate-{number}",
        f"On {day}, I plan to use {market}'s North entrance at the 18:30 opening. What gate code is listed?",
        (Step("read_gate_windows", {"market": market, "day": day}, {"windows": windows}),),
        code,
        tools,
    )


def _stamp_rubbing(number: int, code: str) -> Task:
    tools = (
        tool(
            "list_mint_series", "List mint batches filed under a series name.", mint_name="Mint", series_name="Series"
        ),
        tool("resolve_die_catalog", "Read a finished batch's catalog references.", batch_key="Batch number"),
        tool(
            "fetch_stamp_rubbing",
            "Read the catalog mark recorded on a stamp rubbing.",
            rubbing_ref="Rubbing reference",
        ),
        tool("fetch_batch_photo", "Read annotations on a photo.", photo_ref="Photo reference"),
        tool("list_mint_visits", "List tour availability at a mint.", mint_name="Mint"),
    )
    mint, series = f"Slate Street Mint {number}", f"Moth Jubilee {355 - number}"
    batch_key, rubbing_ref = f"DM-{3640 + number * 5}", f"RB-{8195 + number}"
    batches = [
        {"batch_key": f"DM-{8500 + number}", "material": "nickel", "stage": "finished"},
        {"batch_key": batch_key, "material": "copper", "stage": "finished"},
        {"batch_key": f"DM-{3060 + number}", "material": "copper", "stage": "draft"},
    ]
    return Task(
        f"stamp-rubbing-{number}",
        f"{series} at {mint} includes a finished copper batch. Which catalog mark is recorded on its stamp rubbing?",
        (
            Step("list_mint_series", {"mint_name": mint, "series_name": series}, {"batches": batches}),
            Step(
                "resolve_die_catalog",
                {"batch_key": batch_key},
                {"rubbing_ref": rubbing_ref, "photo_ref": f"PH-{3160 + number}"},
            ),
            Step("fetch_stamp_rubbing", {"rubbing_ref": rubbing_ref}, {"catalog_mark": code}),
        ),
        code,
        tools,
    )


def _reef_sample(number: int, code: str) -> Task:
    tools = (
        tool(
            "open_coral_sample", "Read a sample at the given survey station.", station_ref="Station", vial_tag="Vial"
        ),
        tool("open_coral_site_plan", "Read the station's site plan code.", station_ref="Station"),
        tool("open_laboratory_box", "Look up a box by its outer label.", box_label="Box label"),
    )
    station, vial = f"Lantern Shoal {207 + number}", f"VI-{1071 + number * 6}"
    return Task(
        f"coral-assay-{number}",
        f"Station {station}, coral vial {vial}. I need the assay code from that vial.",
        (Step("open_coral_sample", {"station_ref": station, "vial_tag": vial}, {"assay_code": code}),),
        code,
        tools,
    )


def _balloon_log(number: int, code: str) -> Task:
    tools = (
        tool("scan_sonde_flights", "List balloon flights in a zone on a date.", zone_code="Zone", service_day="Date"),
        tool(
            "read_landing_notation", "Read the landing code for a completed balloon flight.", flight_tag="Flight tag"
        ),
        tool("read_launch_notation", "Read the launch code for a balloon flight.", flight_tag="Flight tag"),
        tool("scan_weather_forecast", "Read the zone's weather forecast.", zone_code="Zone"),
    )
    zone, day = f"Ridgeway-{71 + number}", f"2027-05-{number + 5:02}"
    flight_tag = f"SND-{6300 + number * 4}"
    flights = [
        {"flight_tag": f"SND-{7210 + number}", "wind_kph": 26, "result": "aborted"},
        {"flight_tag": flight_tag, "wind_kph": 18, "result": "landed"},
        {"flight_tag": f"SND-{6280 + number}", "wind_kph": 11, "result": "landed"},
    ]
    return Task(
        f"balloon-log-{number}",
        f"Tell me the landing code for the flight that landed in the strongest wind in {zone} on {day}.",
        (
            Step("scan_sonde_flights", {"zone_code": zone, "service_day": day}, {"flights": flights}),
            Step("read_landing_notation", {"flight_tag": flight_tag}, {"landing_code": code}),
        ),
        code,
        tools,
    )


def _clay_court(number: int, code: str) -> Task:
    tools = (
        tool(
            "read_court_assignments",
            "List tournament courts assigned to each session.",
            club_code="Club",
            slot="Session",
        ),
        tool("lookup_tennis_member", "Find a player's membership code.", member_ref="Member ID"),
        tool("read_tournament_scores", "Read completed matches by session.", slot="Session"),
        tool("read_surface_guide", "Read care guidance for a court surface.", surface_name="Surface"),
    )
    club, slot = f"Granite Terrace {number + 2}", f"Dusk {123 + number}"
    courts = [
        {"covered": True, "surface": "grass", "access_code": f"GT-{792 + number}"},
        {"covered": False, "surface": "clay", "access_code": f"GT-{895 + number}"},
        {"covered": True, "surface": "clay", "access_code": code},
    ]
    return Task(
        f"court-assignment-{number}",
        f"During {slot} at {club}, I need the access code for the covered clay court assigned to the tournament.",
        (Step("read_court_assignments", {"club_code": club, "slot": slot}, {"courts": courts}),),
        code,
        tools,
    )


def _instrument_receipt(number: int, code: str) -> Task:
    tools = (
        tool(
            "locate_acoustic_screenings",
            "List acoustic screenings for an exhibit and an instrument family.",
            exhibit_title="Exhibit",
            family_name="Instrument family",
        ),
        tool(
            "retrieve_screening_ledger",
            "Read the ledger identifiers for an acoustic screening.",
            screening_ref="Screening",
        ),
        tool("open_calibration_receipt", "Read the receipt for a calibration.", receipt_id="Receipt identifier"),
        tool("open_cleaning_receipt", "Read the receipt for a cleaning.", receipt_id="Receipt identifier"),
        tool("retrieve_exhibit_ticket", "Read an admission ticket.", exhibit_title="Exhibit"),
    )
    exhibit, family = f"Echo Alcove {21 + number}", ("woodwinds", "strings", "percussion")[number % 3]
    ref, receipt = f"AC-{5200 + number * 5}", f"RC-{1801 + number}"
    screenings = [
        {"state": "scheduled", "year": 2026, "screening_ref": f"AC-{6200 + number}"},
        {"state": "complete", "year": 2026, "screening_ref": f"AC-{7200 + number}"},
        {"state": "complete", "year": 2024, "screening_ref": ref},
    ]
    return Task(
        f"instrument-receipt-{number}",
        f"For {family} in the {exhibit} exhibit, use the earliest completed acoustic screening. "
        "I want the number printed on its calibration receipt.",
        (
            Step(
                "locate_acoustic_screenings",
                {"exhibit_title": exhibit, "family_name": family},
                {"screenings": screenings},
            ),
            Step(
                "retrieve_screening_ledger",
                {"screening_ref": ref},
                {"calibration_receipt": receipt, "cleaning_receipt": f"RC-{2101 + number}"},
            ),
            Step("open_calibration_receipt", {"receipt_id": receipt}, {"printed_number": code}),
        ),
        code,
        tools,
    )


def _eval_suite(
    builders: tuple[Callable[[int, str], Task], ...], count: int, seed: int, prefix: str, system: str
) -> list[Task]:
    rng = Random(seed)
    codes = iter(rng.sample(range(32768, 2**20), len(builders) * count))
    cases = []
    for build in builders:
        for number in range(1, count + 1):
            task = build(number, f"{prefix}-{next(codes):05X}")
            cases.append(replace(task, tools=tuple(rng.sample(task.tools, len(task.tools))), system_message=system))
    rng.shuffle(cases)
    return cases


def dev_tasks() -> list[Task]:
    return _eval_suite(
        (_boat_label, _restoration_dose, _chess_round, _print_plate),
        5,
        3854,
        "DV",
        "Use the tools to verify the answer one call at a time. Send only the requested code when you have it.",
    )


def fresh_tasks() -> list[Task]:
    return _eval_suite(
        (_planetarium_card, _trail_survey, _market_gate, _stamp_rubbing),
        10,
        6391,
        "FX",
        "Check the requested detail using the tools. Make one call at a time and return just the result code.",
    )


def confirmation_tasks() -> list[Task]:
    return _eval_suite(
        (_reef_sample, _balloon_log, _clay_court, _instrument_receipt),
        10,
        7285,
        "CF",
        "Verify details with the supplied functions. Use one call at a time and answer with the exact code only.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-identifier-examples", action="store_true")
    args = parser.parse_args()
    count = write_training_dataset(
        args.output, args.limit, include_identifier_examples=args.include_identifier_examples
    )
    sys.stdout.write(f"Wrote {count} tool-use conversations to {args.output}\n")


if __name__ == "__main__":
    main()
