"""Generate tool-use SFT rows for literal argument copying and endpoint selection."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

from tool_data import TRAINING_SYSTEM
from tool_eval import Step, Task, tool
from tool_refine_data import refinement_rows

REPLAY_ROWS = 140


@dataclass(frozen=True)
class Register:
    key: str
    entry: str
    certificate: str
    location: str
    label: str
    location_arg: str
    label_arg: str


REGISTERS = (
    Register(
        "roller_checks",
        "roller check",
        "inspection tab",
        "Vermilion Linehouse",
        "Dock Crown Roller",
        "linehouse",
        "checklist_label",
    ),
    Register(
        "filter_rounds",
        "filter change",
        "service chit",
        "Nacarat Extraction Hall",
        "Dust Curtain",
        "plant",
        "service_title",
    ),
    Register(
        "dock_sweep",
        "sweep report",
        "condition tag",
        "Canewick Service Gantry",
        "Guide Track Panel",
        "gantry",
        "printed_caption",
    ),
    Register(
        "flow_meter",
        "meter inspection",
        "calibration leaf",
        "Hailworth Meter Center",
        "Bench Flow Register",
        "station",
        "inspection_name",
    ),
    Register(
        "mirror_wash",
        "mirror wash entry",
        "finish slip",
        "Kestrelglass Observatory",
        "Quartz Mirror Queue",
        "observatory",
        "display_name",
    ),
    Register(
        "sky_mosaic",
        "mosaic processing record",
        "mosaic seal",
        "Anvil Ridge Sky Station",
        "Crane Arc Mosaic",
        "array_site",
        "survey_label",
    ),
    Register(
        "photometry",
        "photometry run",
        "frame review card",
        "Nettlebank Photometer Wing",
        "Cadmium Flat Frames",
        "wing",
        "run_title",
    ),
    Register(
        "lunar_logs",
        "exposure log",
        "plate stamp",
        "Garnet Hill Night Lab",
        "Waxing Limb Sequence",
        "night_lab",
        "log_name",
    ),
    Register(
        "collet_sets",
        "collet stock entry",
        "stockroom tag",
        "Ironleaf Tool Store",
        "Fluted Sleeve Set",
        "store",
        "stock_label",
    ),
    Register(
        "filament_bins",
        "filament order",
        "materials slip",
        "Wychprint Supply Floor",
        "Saffron Polymer Bin",
        "supply_floor",
        "order_label",
    ),
    Register(
        "clamp_rails",
        "clamp refill entry",
        "shelf card",
        "Pinestone Bench Warehouse",
        "Long Rail Clamp",
        "warehouse",
        "shelf_label",
    ),
    Register(
        "knurling_wheels",
        "wheel requisition",
        "issue stub",
        "Oxbow Spares Crib",
        "Crossgrain Wheel Set",
        "crib",
        "part_label",
    ),
)


def _precision_cases() -> list[Task]:
    rng = Random(481509)
    cases = []
    for register_index, register in enumerate(REGISTERS):
        key, entry, certificate = register.key, register.entry, register.certificate
        lookup_name, entry_name, certificate_name = f"find_{key}", f"get_{key}_entry", f"get_{key}_certificate"
        if register_index % 2:
            lookup_name, entry_name, certificate_name = f"{key}_by_label", f"{key}_entry", f"{key}_entry_certificate"
        routing_name = f"{key}_dispatch_slip"
        location_key, label_key = register.location_arg, register.label_arg
        location_schema = {location_key: "Registered location"} if register_index % 3 == 0 else {}
        schemas = (
            tool(
                lookup_name,
                f"Find a current {entry} by label and location.",
                **{location_key: "Registered location", label_key: "Displayed label"},
            ),
            tool(entry_name, f"Read a {entry}.", entry_id="Entry ID", **location_schema),
            tool(
                certificate_name,
                f"Read an issued {certificate}.",
                certificate_id="Certificate ID",
                **location_schema,
            ),
            tool(
                routing_name,
                "Get the assigned location and work label from a dispatch slip.",
                slip_number="Dispatch slip number",
            ),
            tool(
                f"{key}_asset_plate",
                "Read an asset plate.",
                serial_number="Asset serial",
            ),
        )
        for instance in range(7):
            number = rng.randint(30, 799)
            family = ("Batch Fern", "Series Slate", "Family Sable")[register_index % 3]
            label = (
                f"{register.label} (North Rack {number:03d})",
                f"{register.label} / {family} K{number:03d}-{register_index + 11}B",
                f"{register.label} v2.{number:03d}",
                f"{register.label} rev. {number:03d} (Night Shift)",
                f"00{number:03d} {rng.randint(10, 89):02d}",
                f"{register.label}  {number} / Side A",
                f"{register.label} ({number}/B) v3.{number % 100:02d}",
            )[instance]
            location = (
                f"{register.location} ({4 + instance // 4:02d})",
                f"{register.location} {number} / Depot C",
                f"{register.location} {number}-East Bench",
                f"{register.location} {number}  Counter 04",
            )[instance % 4]
            stem = f"PR{register_index + 15}-{rng.randint(3000, 9999)}{instance}"
            suffixes = rng.sample(("01", "03", "10", "11", "13", "30", "31", "33"), 6)
            entry_id, certificate_id, prior_id, prior_certificate, slip_id, serial = (
                f"{stem}-{suffix}" for suffix in suffixes
            )
            entry_code, certificate_code = (f"PX-{value:05X}" for value in rng.sample(range(65536, 2**20), 2))
            local_args = {location_key: location} if location_schema else {}
            listed = {
                "former_entry_id": prior_id,
                "entry_id": entry_id,
            }
            if instance % 2:
                listed["issued_certificate_id"] = certificate_id
            lookup = Step(lookup_name, {location_key: location, label_key: label}, listed)
            detail = Step(
                entry_name,
                {"entry_id": entry_id, **local_args},
                {
                    "entry_code": entry_code,
                    "issued_certificate_id": certificate_id,
                    "previous_certificate_id": prior_certificate,
                },
            )
            issued = Step(
                certificate_name, {"certificate_id": certificate_id, **local_args}, {"stamp_code": certificate_code}
            )
            route = Step(
                routing_name,
                {"slip_number": slip_id},
                {
                    "destination": location,
                    "work_label": label,
                    "asset_serial": serial,
                    "prior_entry_id": prior_id,
                },
            )

            label_entry = (
                f"I have asset serial {serial}. What is the current code for the {entry} labeled {label!r} at {location!r}?",
                f"{location} has a current {entry} titled {label!r}. Entry {prior_id} is from the previous shift. "
                "Please send the new entry code.",
                f"Which code was assigned to {label!r} in the {location!r} register? The equipment plate says {serial}.",
                f"From {location!r}, I need the main {entry} code for {label!r}. The old paperwork shows {prior_id}.",
            )
            label_certificate = (
                f"Serial {serial} is on the plate for {label!r} at {location!r}. "
                f"I need the stamp code on the issued {certificate}.",
                f"Please pull the stamp code from the {certificate} for {label!r}, at {location!r}. "
                f"The previous entry reference was {prior_id}.",
                f"At {location}, the board says {label!r}. What does its issued {certificate} say for the stamp code? "
                f"The equipment's serial is {serial}.",
            )
            references = (
                f"The {location!r} sheet for {label!r} lists certificate {certificate_id} and entry {entry_id}.",
                f"I have entry ID {entry_id} for {label!r} at {location!r}. "
                f"The same sheet lists certificate ID {certificate_id}.",
                f"{location!r}, entry {entry_id}, asset serial {serial}, issued certificate {certificate_id}.",
            )[instance % 3]
            entry_request = (
                "Can you send the main entry's code?",
                f"I need the code from the {entry} itself.",
                "Which code is filed on the main entry?",
            )
            certificate_request = (
                f"Which stamp code is printed on the issued {certificate}?",
                "Can you send the stamp code from the certificate?",
                f"Give me the code stamped on the {certificate}.",
            )
            routing_prompt = (
                f"Dispatch slip {slip_id} gives the posted location and label for this {entry}. "
                "What's the entry code in the register?",
                f"Help me close dispatch slip {slip_id}. It points to a posted {entry}. I just need that entry's code.",
                f"Using dispatch slip {slip_id}, what code is recorded on the destination's current {entry}?",
            )
            certificate_steps = (lookup, issued) if instance % 2 else (lookup, detail, issued)
            flows = (
                ("label-entry", rng.choice(label_entry), (lookup, detail), entry_code),
                ("label-certificate", rng.choice(label_certificate), certificate_steps, certificate_code),
                ("direct-entry", f"{references} {rng.choice(entry_request)}", (detail,), entry_code),
                ("direct-certificate", f"{references} {rng.choice(certificate_request)}", (issued,), certificate_code),
                ("dispatch", rng.choice(routing_prompt), (route, lookup, detail), entry_code),
            )
            for name, prompt, steps, answer in flows:
                tools = tuple(rng.sample(schemas, len(schemas)))
                cases.append(Task(f"precision-{key}-{instance}-{name}", prompt, steps, answer, tools, TRAINING_SYSTEM))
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


def precision_rows() -> list[dict[str, Any]]:
    """Return the new conversations interleaved with a fixed sample of prior training rows."""
    rng = Random(927150)
    rows = [_training_row(case) for case in _precision_cases()] + rng.sample(refinement_rows(), REPLAY_ROWS)
    rng.shuffle(rows)
    return rows


def write_precision_dataset(destination: Path, limit: int | None = None) -> int:
    """Write the training rows in the wire format Halo parses before prompting."""
    rows = precision_rows()
    if limit is not None and not 1 <= limit <= len(rows):
        raise ValueError(f"Expected between 1 and {len(rows)} rows, received {limit}")
    rows = rows[:limit]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as output:
        for row in rows:
            # JSON text preserves row-specific schema and argument keys through Arrow.
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    function["arguments"] = json.dumps(function["arguments"])
            row["tools"] = json.dumps(row["tools"])
            output.write(json.dumps(row) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    count = write_precision_dataset(args.output, args.limit)
    sys.stdout.write(f"Wrote {count} precision conversations to {args.output}\n")


if __name__ == "__main__":
    main()
