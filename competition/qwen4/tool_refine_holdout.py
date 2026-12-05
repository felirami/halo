"""Frozen tool-call evaluation cases for the refinement experiment."""

from dataclasses import replace
from random import Random

from tool_eval import Step, Task, tool

SYSTEM = "Check the request using the supplied tools. Use one call at a time. Reply with only the code you find."


def rotate(rows: list[dict], offset: int) -> list[dict]:
    start = offset % len(rows)
    return rows[start:] + rows[:start]


def skate_fitting(index: int, answer: str) -> Task:
    rink = f"Glassloop Pavilion ({index + 2:02d})"
    pair = f"PRS-{33 + index:04d}/B{index}"
    booking = f"SKATER-{7001 + index}"
    tools = (
        tool(
            "rink_skate_fit_card",
            "Read one skate's fitting card from the rental rack by rink, pair tag and foot.",
            rink_name="Rink name",
            pair_tag="Inventory tag on the skate pair",
            foot="left or right",
        ),
        tool("rink_rental_reservation", "Read a customer booking by booking code.", booking_code="Booking code"),
        tool("rink_locker_ticket", "Read a visitor's locker ticket.", locker_id="Locker number"),
    )
    return Task(
        f"rk-skate-fit-{index}",
        f"At {rink}, what fitting code is on the left skate of pair {pair}? Booking {booking} is the old reservation.",
        (
            Step(
                "rink_skate_fit_card",
                {"rink_name": rink, "pair_tag": pair, "foot": "left"},
                {"fitting_code": answer, "requisition_code": f"RQ-{3700 + index}"},
            ),
        ),
        answer,
        tools,
    )


def origami_crease_map(index: int, answer: str) -> Task:
    booklet = f"Accordion Animals / Volume {index + 11}"
    pattern = f"Dragonfly, tab {index + 4}"
    edition = f"ORI-{21 + index:04d}/K"
    receipt = f"Crease-Sheet: CP-{140 + index}/A"
    tools = (
        tool(
            "origami_pattern_editions",
            "List edition records for a named fold pattern in a booklet.",
            booklet_title="Exact booklet title",
            pattern_label="Exact fold pattern label",
        ),
        tool("origami_edition_sheet_links", "List the sheet references for one edition.", edition_ref="Edition ID"),
        tool(
            "origami_read_crease_sheet",
            "Read the approval code on a linked crease sheet.",
            sheet_ref="Sheet reference",
        ),
        tool("origami_supply_label", "Read a printed wrapping slip.", wrap_ref="Wrapping slip reference"),
    )
    editions = rotate(
        [
            {"edition_ref": f"ORI-{80 + index:04d}/K", "paper": "kraft", "revision": 7, "status": "draft"},
            {"edition_ref": edition, "paper": "kraft", "revision": 6, "status": "released"},
            {"edition_ref": f"ORI-{99 + index:04d}/S", "paper": "silk", "revision": 6, "status": "released"},
            {"edition_ref": f"ORI-{47 + index:04d}/K", "paper": "kraft", "revision": 3, "status": "released"},
        ],
        index,
    )
    return Task(
        f"rk-fold-map-{index}",
        f"In {booklet}, give the approval code from the crease sheet for '{pattern}', the latest released kraft edition.",
        (
            Step(
                "origami_pattern_editions",
                {"booklet_title": booklet, "pattern_label": pattern},
                {"editions": editions},
            ),
            Step(
                "origami_edition_sheet_links",
                {"edition_ref": edition},
                {"crease_sheet": receipt, "wrapping_slip": f"Wrap: WP-{810 + index}/P"},
            ),
            Step("origami_read_crease_sheet", {"sheet_ref": receipt}, {"approval_code": answer}),
        ),
        answer,
        tools,
    )


def puzzle_piece_count(index: int, answer: str) -> Task:
    library = f"Square Corner Exchange #{index + 1}"
    label = f"Harbour Steps / Box {index + 28}"
    bin_id = f"JIG/{63 + index:04d}-C"
    tools = (
        tool(
            "puzzle_exchange_bin_list",
            "List all bins for a matching jigsaw title in an exchange.",
            exchange="Exchange name",
            lid_title="Title printed on the lid",
        ),
        tool("puzzle_exchange_count_card", "Read the count card in a bin.", bin_tag="Exact jigsaw bin tag"),
        tool("puzzle_exchange_member_card", "Find a borrower's member details.", member_card="Member ID"),
    )
    bins = rotate(
        [
            {"bin_tag": bin_id, "size": "1000 pieces", "status": "counted", "counted_week": 42},
            {"bin_tag": f"JIG/{80 + index:04d}-C", "size": "1000 pieces", "status": "counted", "counted_week": 38},
            {"bin_tag": f"JIG/{414 + index:04d}-C", "size": "500 pieces", "status": "counted", "counted_week": 45},
            {"bin_tag": f"JIG/{104 + index:04d}-U", "size": "1000 pieces", "status": "awaiting count"},
        ],
        index,
    )
    return Task(
        f"rk-puzzle-count-{index}",
        f"At {library}, the box says {label}. I need the card code for the most recently counted 1000-piece copy.",
        (
            Step("puzzle_exchange_bin_list", {"exchange": library, "lid_title": label}, {"bins": bins}),
            Step("puzzle_exchange_count_card", {"bin_tag": bin_id}, {"card_code": answer}),
        ),
        answer,
        tools,
    )


def headphone_replacement(index: int, answer: str) -> Task:
    model = f"Cloudbeam H{29 + index:03d} (rev B)"
    cable = f"Braided cable / family CL-{83 + index:04d}"
    serial = f"BT-SERIAL-{180 + index:05d}"
    tools = (
        tool(
            "headset_cable_part_matrix",
            "List cable variants for an exact headset model and cable family.",
            headset_model="Full model label",
            cable_family="Cable family label",
        ),
        tool(
            "headset_serial_card", "Read the original registration card for a serial.", serial_label="Headset serial"
        ),
        tool("headset_charger_card", "Read a charger entry by plug type.", plug_type="Charger plug type"),
    )
    parts = rotate(
        [
            {"surface": "braided", "plug": "straight", "part_code": answer},
            {"surface": "braided", "plug": "right-angle", "part_code": f"CBL-{240 + index}"},
            {"surface": "smooth", "plug": "straight", "part_code": f"CBL-{640 + index}"},
        ],
        index,
    )
    return Task(
        f"rk-headset-cable-{index}",
        f"Which part code is for the straight plug under {cable} on {model}? Serial {serial} is from the replaced set.",
        (
            Step(
                "headset_cable_part_matrix",
                {"headset_model": model, "cable_family": cable},
                {"replacement_parts": parts},
            ),
        ),
        answer,
        tools,
    )


def coffee_cupping(index: int, answer: str) -> Task:
    panel = f"Pasado Coffee Circle / table {index + 4}"
    bag = f"Mist Walk R{index + 13} (blind)"
    ticket = f"CUP-{107 + index:05d}/M-1"
    tools = (
        tool(
            "cupping_panel_blind_entries",
            "List roast entries sharing a blind bag caption at the named panel.",
            panel_label="Cupping panel label",
            blind_bag="Bag caption",
        ),
        tool("cupping_panel_ticket", "Read the submission code on a cupping ticket.", cup_ticket="Exact ticket ID"),
        tool("cupping_panel_venue_badge", "Read the venue badge.", panel_label="Panel label"),
    )
    cups = rotate(
        [
            {"cup_ticket": f"CUP-{500 + index:05d}/D-1", "roast": "dark", "flavour_score": 94, "status": "accepted"},
            {"cup_ticket": ticket, "roast": "medium", "flavour_score": 88, "status": "accepted"},
            {"cup_ticket": f"CUP-{900 + index:05d}/M-1", "roast": "medium", "flavour_score": 91, "status": "void"},
            {"cup_ticket": f"CUP-{800 + index:05d}/M-1", "roast": "medium", "flavour_score": 84, "status": "accepted"},
        ],
        index,
    )
    return Task(
        f"rk-coffee-panel-{index}",
        f"Find the submission code for the highest-scoring accepted medium roast of '{bag}' at {panel}.",
        (
            Step("cupping_panel_blind_entries", {"panel_label": panel, "blind_bag": bag}, {"cups": cups}),
            Step("cupping_panel_ticket", {"cup_ticket": ticket}, {"submission_code": answer}),
        ),
        answer,
        tools,
    )


def weatherstrip_receipt(index: int, answer: str) -> Task:
    property_name = f"Sun Gap Model Flat / Block {index + 3}"
    opening = f"Reading nook #{10 + index}, lower sash"
    inspection_id = f"WX/{31 + index:04d}-R"
    report_id = f"MTR-QA-{360 + index:05d}:RET"
    tools = (
        tool(
            "weatherstrip_inspections_for_opening",
            "List inspections of one labelled opening on a property.",
            property_label="Property label",
            opening_name="Exact opening label",
        ),
        tool(
            "weatherstrip_inspection_run",
            "Read the evidence references for one inspection.",
            inspection_id="Inspection ID",
        ),
        tool("weatherstrip_meter_readback", "Read a meter report's seal code.", meter_report_id="Meter report ID"),
        tool("weatherstrip_strip_stock", "Read a material batch's stock sticker.", stock_batch="Stock batch label"),
    )
    inspections = rotate(
        [
            {"inspection_id": f"WX/{61 + index:04d}-P", "kind": "initial", "status": "passed", "week": 12},
            {"inspection_id": inspection_id, "kind": "retest", "status": "passed", "week": 13},
            {"inspection_id": f"WX/{151 + index:04d}-R", "kind": "retest", "status": "pending", "week": 15},
        ],
        index,
    )
    return Task(
        f"rk-weatherstrip-{index}",
        f"I need the meter seal code from the passed retest for {opening} at {property_name}.",
        (
            Step(
                "weatherstrip_inspections_for_opening",
                {"property_label": property_name, "opening_name": opening},
                {"inspections": inspections},
            ),
            Step(
                "weatherstrip_inspection_run",
                {"inspection_id": inspection_id},
                {"meter_report_id": report_id, "strip_stock": f"STR-{760 + index}"},
            ),
            Step("weatherstrip_meter_readback", {"meter_report_id": report_id}, {"seal_code": answer}),
        ),
        answer,
        tools,
    )


def treasure_route_marker(index: int, answer: str) -> Task:
    event = f"Saffron Key Hunt / weekend {index + 10}"
    map_caption = f"Bell Court (phase {index + 2})"
    marker = f"MAP-{300 + index:06d}/N2"
    tools = (
        tool(
            "hunt_map_checkpoint_index",
            "Get all checkpoint markers shown on an event map.",
            hunt_title="Event name",
            map_caption="Caption printed under the map",
        ),
        tool("hunt_get_marker_seal", "Read the code printed on a checkpoint marker.", marker_id="Full marker ID"),
        tool("hunt_team_badge_info", "Read a team's entrant badge.", team_badge="Team badge label"),
    )
    markers = rotate(
        [
            {"marker_id": f"MAP-{700 + index:06d}/N2", "heading": "north", "level": 2, "access": "staff only"},
            {"marker_id": f"MAP-{100 + index:06d}/N1", "heading": "north", "level": 1, "access": "players"},
            {"marker_id": marker, "heading": "north", "level": 2, "access": "players"},
            {"marker_id": f"MAP-{600 + index:06d}/S2", "heading": "south", "level": 2, "access": "players"},
        ],
        index,
    )
    return Task(
        f"rk-hunt-marker-{index}",
        f"On the '{map_caption}' map of {event}, what's the seal code at the level 2 north marker that players can use?",
        (
            Step(
                "hunt_map_checkpoint_index",
                {"hunt_title": event, "map_caption": map_caption},
                {"checkpoint_markers": markers},
            ),
            Step("hunt_get_marker_seal", {"marker_id": marker}, {"seal_code": answer}),
        ),
        answer,
        tools,
    )


def bike_rack_tag(index: int, answer: str) -> Task:
    courtyard = f"Blue Stair Plaza #{index + 17}"
    style = f"Arc rack / family {index + 40}"
    slot_ticket = f"BKR-{43 + index:04d}/AC"
    tag_handle = f"INS-{262 + index:05d}-READY"
    tools = (
        tool(
            "bike_rack_install_slots",
            "List installation slots for a rack style in a courtyard.",
            courtyard_name="Courtyard label",
            rack_style="Exact rack style",
        ),
        tool(
            "bike_rack_install_plan",
            "Read all tags for one installation slot.",
            slot_ticket="Installation slot ticket",
        ),
        tool("bike_rack_read_inspection_tag", "Read the permit code on a tag.", tag_handle="Inspection tag handle"),
        tool("bike_rack_renter_permit", "Read a personal bicycle parking permit.", owner_ref="Renter account key"),
    )
    slots = rotate(
        [
            {"slot_ticket": f"BKR-{81 + index:04d}/RS", "distance_m": 4, "status": "reserved"},
            {"slot_ticket": slot_ticket, "distance_m": 8, "status": "available"},
            {"slot_ticket": f"BKR-{97 + index:04d}/AC", "distance_m": 13, "status": "available"},
        ],
        index,
    )
    return Task(
        f"rk-bike-rack-{index}",
        f"At {courtyard}, give me the inspection tag's permit code for the available {style} slot nearest the entrance.",
        (
            Step(
                "bike_rack_install_slots",
                {"courtyard_name": courtyard, "rack_style": style},
                {"slots": slots, "distance_reference": "entrance"},
            ),
            Step(
                "bike_rack_install_plan",
                {"slot_ticket": slot_ticket},
                {"inspection_tag": tag_handle, "renter_account": f"BICYCLE-{800 + index}"},
            ),
            Step("bike_rack_read_inspection_tag", {"tag_handle": tag_handle}, {"permit_code": answer}),
        ),
        answer,
        tools,
    )


def refinement_holdout_tasks() -> list[Task]:
    """Return the held-out tasks in their fixed evaluation order."""
    builders = (
        skate_fitting,
        origami_crease_map,
        puzzle_piece_count,
        headphone_replacement,
        coffee_cupping,
        weatherstrip_receipt,
        treasure_route_marker,
        bike_rack_tag,
    )
    rng = Random(12794)
    answers = iter(rng.sample(range(0x10000, 0x100000), 40))
    cases = []
    for build in builders:
        for index in range(1, 6):
            case = build(index, f"RF-{next(answers):05X}")
            assert case.tools is not None
            cases.append(replace(case, tools=tuple(rng.sample(case.tools, len(case.tools))), system_message=SYSTEM))
    rng.shuffle(cases)
    return cases
