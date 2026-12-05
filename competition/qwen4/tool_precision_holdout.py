"""Independent tool-call cases for the precision continuation."""

from collections.abc import Callable
from dataclasses import replace
from random import Random

from tool_eval import Step, Task, tool
from tool_refine_holdout import refinement_holdout_tasks

REGRESSION_NAMES = ("rk-headset-cable-1", "rk-headset-cable-3", "rk-headset-cable-4", "rk-skate-fit-2")


def _rotate(records: list[dict], number: int) -> list[dict]:
    offset = number % len(records)
    return records[offset:] + records[:offset]


def _surtitles(number: int, code: str) -> Task:
    venue = "Madrigal Loft / Balcony"
    titles = ("Soft Thunder", "Wooden Moon", "Odd Hours", "The Weaver's Cloud", "Salt Over Snow")
    title = f"{titles[number]} (evening)"
    screen = ("left board", "right board", "balcony relay", "right board", "left board")[number]
    sleeve = f"PROM-{8160 + number}/A"
    tools = (
        tool(
            "surtitles_panel_cue",
            "Read the live caption cue code assigned to a named performance and a specific display panel.",
            venue="Exact venue label",
            performance="Performance title including any edition suffix",
            panel="Panel label",
        ),
        tool(
            "surtitles_programme_sleeve", "Read the print code for a programme sleeve.", sleeve_ref="Sleeve reference"
        ),
        tool(
            "surtitles_draft_ticket", "Read an editor's draft correction ticket.", draft_ref="Draft ticket reference"
        ),
    )
    prompt = (
        f"At {venue}, give me the live caption cue code for {title} on the {screen}. {sleeve} is the print sleeve.",
        f"The running sheet mentions {title} at {venue}, but we are reordering programme sleeve {sleeve}. "
        "Which print code belongs on that sleeve?",
        f"What live cue is routed to the {screen} at {venue} for the listing '{title}'? The packet says {sleeve}.",
        f"Confirm the {screen} caption cue for '{title}' at {venue}. I already have programme sleeve {sleeve}.",
        f"Need the print code for sleeve {sleeve}. Leave the live caption cue for {title} at {venue} alone.",
    )[number]
    if number in (1, 4):
        step = Step("surtitles_programme_sleeve", {"sleeve_ref": sleeve}, {"print_code": code})
    else:
        step = Step("surtitles_panel_cue", {"venue": venue, "performance": title, "panel": screen}, {"cue_code": code})
    return Task(f"precision-surtitles-{number}", prompt, (step,), code, tools)


def _incline_boarding(number: int, code: str) -> Task:
    landing = (
        "Briar Hill / Town Side",
        "Kestrel Rise (Lower)",
        "Lime Bank / East",
        "Rook Terrace / Town",
        "Sable Ramp (Upper)",
    )[number]
    car = f"CAB-{440 + number}/B"
    reservation = f"CAB-{440 + number}/R"
    doorway = ("north gate", "east gate", "step-free gate", "west gate", "step-free gate")[number]
    tools = (
        tool(
            "incline_gate_boarding_card",
            "Read the boarding mark assigned to a specific landing, carriage and entrance gate.",
            landing="Full landing name",
            car_tag="Carriage identification tag",
            gate="Exact entrance gate label",
        ),
        tool(
            "incline_reservation_receipt",
            "Read a reservation's receipt code from its booking reference.",
            booking_ref="Reservation reference",
        ),
        tool("incline_staff_notice", "Open a staff notice for this inclinator.", notice_ref="Staff notice reference"),
    )
    prompt = (
        f"For carriage {car} at {landing}, which boarding mark is listed at the {doorway}? "
        f"{reservation} is just the existing reservation.",
        f"Which mark should I use to board {car} via the {doorway} at {landing}? My reservation shows {reservation}.",
        f"Before I go to the {doorway} at {landing}, look up the receipt code for reservation {reservation}. "
        f"The carriage will be {car}.",
        f"I'm meeting carriage {car} from the {doorway} at {landing}. Need the gate's boarding mark. "
        f"I already know reservation {reservation}.",
        f"Give me the receipt code for {reservation}. The boarding card for {car} at {landing} is already on my phone.",
    )[number]
    if number in (2, 4):
        step = Step("incline_reservation_receipt", {"booking_ref": reservation}, {"receipt_code": code})
    else:
        step = Step(
            "incline_gate_boarding_card",
            {"landing": landing, "car_tag": car, "gate": doorway},
            {"boarding_mark": code},
        )
    return Task(f"precision-incline-{number}", prompt, (step,), code, tools)


def _swim_lane(number: int, code: str) -> Task:
    pool = ("Lichen Baths", "Banyan Steps Pool", "Blueglass Water Hall", "Elm Basin", "Marmot Aquatic Hall")[number]
    lesson = f"Quiet Start (Saturday {9 + number:02d}:20)"
    lane = ("lane 3 / shallow", "lane 5 / near", "lane 2 / shallow", "lane 1 / near", "lane 4 / shallow")[number]
    session = f"SS{71 + number}-L03"
    locker = f"SS{71 + number}-K03"
    tools = (
        tool(
            "swim_list_lane_sessions",
            "Find lane assignments for a pool lesson.",
            pool="Pool name",
            lesson="Exact lesson label",
        ),
        tool(
            "swim_lane_checkin_code",
            "Read the check-in code for one assigned lane session.",
            session="Lane session reference",
        ),
        tool("swim_lesson_locker_code", "Read a lesson's locker code.", locker_card="Locker card reference"),
    )
    assignments = _rotate(
        [
            {
                "lane": "lane 6 / far",
                "status": "open",
                "session": f"SS{71 + number}-L04",
                "locker_card": f"SS{71 + number}-K04",
            },
            {"lane": lane, "status": "open", "session": session, "locker_card": locker},
            {
                "lane": lane,
                "status": "cancelled",
                "session": f"SS{71 + number}-L02",
                "locker_card": f"SS{71 + number}-K02",
            },
        ],
        number,
    )
    prompt = (
        f"At {pool}, what's the check-in code for the open '{lesson}' assignment marked {lane}?",
        f"I'm checking in to '{lesson}' at {pool}. Please read the check-in code for the open {lane} session.",
        f"I was assigned {lane} for '{lesson}' at {pool}. Can you verify its check-in code from the open assignment?",
        f"I need the locker code for the open {lane} assignment at {pool} for '{lesson}'.",
        f"Give me the check-in code for the open session for {lane}, under '{lesson}' at {pool}.",
    )[number]
    if number == 3:
        last = Step("swim_lesson_locker_code", {"locker_card": locker}, {"locker_code": code})
    else:
        last = Step("swim_lane_checkin_code", {"session": session}, {"checkin_code": code})
    start = Step("swim_list_lane_sessions", {"pool": pool, "lesson": lesson}, {"assignments": assignments})
    return Task(f"precision-swim-{number}", prompt, (start, last), code, tools)


def _food_fair_counter(number: int, code: str) -> Task:
    stall = ("Clay Apron", "Chestnut Cart", "Moth & Spoon", "Two Spoons East", "Junco Table")[number]
    menu = ("Night Rice", "Pocket Pudding", "Pepper Ribbons", "Winter Millet", "Peach Pancake")[
        number
    ] + " / small plate"
    token = f"TAST-{220 + number}/B"
    sign = f"TAST-{220 + number}/S"
    tools = (
        tool(
            "fair_counter_serving_roster",
            "List posted serving records for a named menu item at a counter.",
            counter="Counter name",
            menu_item="Exact menu item label",
        ),
        tool(
            "fair_counter_portion_stamp",
            "Read the portion pickup stamp for a serving token.",
            serving_token="Serving identifier",
        ),
        tool(
            "fair_counter_display_sign",
            "Read the artwork print code for one linked placard.",
            placard="Placard identifier",
        ),
    )
    roster = _rotate(
        [
            {"run": "evening", "status": "posted", "serving_token": token, "placard": sign},
            {
                "run": "evening",
                "status": "draft",
                "serving_token": f"TAST-{220 + number}/D",
                "placard": f"TAST-{220 + number}/E",
            },
            {
                "run": "lunch",
                "status": "posted",
                "serving_token": f"TAST-{220 + number}/A",
                "placard": f"TAST-{220 + number}/F",
            },
        ],
        number + 1,
    )
    prompt = (
        f"For '{menu}' at {stall}, what print code should we use on the placard from the posted evening run?",
        f"What's the portion pickup stamp from the posted evening run of '{menu}' at {stall}?",
        f"Only the posted evening roster matters at {stall}. Find the pickup stamp for a portion of '{menu}'.",
        f"I need the pickup stamp for the posted evening serving of '{menu}' from counter {stall}.",
        f"We're putting out evening placards at {stall}. Confirm the print code for '{menu}' from the posted run.",
    )[number]
    if number in (0, 4):
        last = Step("fair_counter_display_sign", {"placard": sign}, {"print_code": code})
    else:
        last = Step("fair_counter_portion_stamp", {"serving_token": token}, {"pickup_stamp": code})
    lookup = Step("fair_counter_serving_roster", {"counter": stall, "menu_item": menu}, {"servings": roster})
    return Task(f"precision-fair-counter-{number}", prompt, (lookup, last), code, tools)


def _courtyard_concert(number: int, code: str) -> Task:
    courtyard = ("Jewelbrick Court", "Hawthorn Square", "Cobble Nest", "Pigeon Mosaic Court", "Oakspan Court")[number]
    event = ("Strings at Dusk", "Ten Songs", "After the Bell", "Music in Miniature", "Street Duets")[
        number
    ] + " (summer set)"
    booking = f"CY{950 + number}/BG"
    circular = f"CY{950 + number}/CR"
    tools = (
        tool(
            "court_music_event_versions",
            "List schedule versions for a named courtyard performance.",
            courtyard="Courtyard name",
            event_label="Full performance label",
        ),
        tool(
            "court_music_entry_pass",
            "Read the audience access code on a booked entry pass.",
            pass_ref="Entry pass reference",
        ),
        tool(
            "court_music_neighbor_circular",
            "Read the print code on the neighborhood circular.",
            circular_ref="Circular reference",
        ),
    )
    versions = _rotate(
        [
            {"version": 5, "status": "approved", "pass_ref": booking, "circular_ref": circular},
            {
                "version": 8,
                "status": "proposed",
                "pass_ref": f"CY{950 + number}/0G",
                "circular_ref": f"CY{950 + number}/0R",
            },
            {
                "version": 4,
                "status": "approved",
                "pass_ref": f"CY{950 + number}/4G",
                "circular_ref": f"CY{950 + number}/4R",
            },
        ],
        number,
    )
    prompt = (
        f"Which audience access code is on the entry pass for '{event}' in {courtyard}, latest approved version?",
        f"Please pull the circular print code for the highest approved version of '{event}' in {courtyard}.",
        f"Proposed schedule changes don't count. At {courtyard}, find the entry pass code for the most recent "
        f"approved version of '{event}'.",
        f"I'm at {courtyard} for '{event}'. What's the audience access code on the pass for the highest approved version?",
        f"Use the latest approved version for '{event}' at {courtyard} and read the audience access code off its entry pass.",
    )[number]
    if number == 1:
        last = Step("court_music_neighbor_circular", {"circular_ref": circular}, {"print_code": code})
    else:
        last = Step("court_music_entry_pass", {"pass_ref": booking}, {"audience_access_code": code})
    lookup = Step("court_music_event_versions", {"courtyard": courtyard, "event_label": event}, {"versions": versions})
    return Task(f"precision-courtyard-music-{number}", prompt, (lookup, last), code, tools)


def _disc_golf_start(number: int, code: str) -> Task:
    course = ("Needlerun", "Lantern Ridge", "Sumac Corner", "Acorn Bank", "Two Cedars")[number]
    round_title = ("July Fours", "Fourteen Oaks", "Green Ribbon", "Evening Loops", "Beginners' Nine")[
        number
    ] + " (open)"
    draw = f"FLIGHT-{381 + number}/D"
    pin = f"MARK-{597 + number}/S"
    map_ref = f"MARK-{597 + number}/M"
    tools = (
        tool(
            "disc_round_draws",
            "List drawing records for an event at a disc golf course.",
            course="Course name",
            round_title="Exact round label",
        ),
        tool("disc_draw_documents", "Read links for a published draw.", draw_ref="Draw reference"),
        tool("disc_start_marker", "Read a starting marker code by linked tag.", marker_tag="Physical marker tag"),
        tool("disc_route_map_print", "Read the production code from a linked course map.", map_ref="Map reference"),
    )
    draws = _rotate(
        [
            {"division": "mixed doubles", "state": "published", "draw_ref": draw},
            {"division": "mixed doubles", "state": "draft", "draw_ref": f"FLIGHT-{381 + number}/P"},
            {"division": "junior doubles", "state": "published", "draw_ref": f"FLIGHT-{381 + number}/J"},
        ],
        number,
    )
    prompt = (
        f"Which starting marker code goes with the published mixed doubles draw for '{round_title}' at {course}?",
        f"At {course}, open the published mixed doubles draw for '{round_title}' and find its starting marker code.",
        f"I need the course map's production code for the published mixed doubles draw of '{round_title}' at {course}.",
        f"For '{round_title}' at {course}, there are several draws. What's the starting marker code for the published "
        "mixed doubles one?",
        f"Please use the published mixed doubles draw at {course} under '{round_title}'. Need the code from its starting marker.",
    )[number]
    if number == 2:
        last = Step("disc_route_map_print", {"map_ref": map_ref}, {"production_code": code})
    else:
        last = Step("disc_start_marker", {"marker_tag": pin}, {"start_marker_code": code})
    return Task(
        f"precision-disc-start-{number}",
        prompt,
        (
            Step("disc_round_draws", {"course": course, "round_title": round_title}, {"draws": draws}),
            Step("disc_draw_documents", {"draw_ref": draw}, {"start_marker_tag": pin, "printed_map_ref": map_ref}),
            last,
        ),
        code,
        tools,
    )


def _daytrip_luggage(number: int, code: str) -> Task:
    hub = ("Greenquay Square", "Whistle Grove", "Plover Walk", "Lower Chalk Steps", "Marten Crossing")[number]
    route = ("Old Viaduct Day Out", "Sedge Water Gardens", "Lace Mill Afternoon", "Cliff Orchard", "West Tidal Flats")[
        number
    ] + " / outward"
    run = f"OUT-{3100 + number}-B"
    claim = f"Case tab: {910 + number}/B (blue)"
    tag = f"Case tab: {910 + number}/B (gray)"
    tools = (
        tool(
            "outing_departure_slots",
            "List scheduled departure slots registered for an outing.",
            hub="Assembly hub name",
            route="Exact route label",
        ),
        tool(
            "outing_luggage_desk_refs",
            "Read luggage desk links for a departure slot.",
            slot="Departure slot reference",
        ),
        tool(
            "outing_claim_tab",
            "Read the pickup code written on one linked luggage claim tab.",
            tab_label="Full claim tab label",
        ),
        tool(
            "outing_carrier_tab",
            "Read the carrier's handoff code recorded on a transfer tab.",
            tab_label="Full transfer tab label",
        ),
    )
    slots = _rotate(
        [
            {"time": "12:10", "state": "cancelled", "slot": f"OUT-{3100 + number}-C"},
            {"time": "12:10", "state": "confirmed", "slot": run},
            {"time": "14:10", "state": "confirmed", "slot": f"OUT-{3100 + number}-D"},
        ],
        number + 1,
    )
    prompt = (
        f"For '{route}' from {hub}, find the carrier handoff code at the confirmed 12:10 luggage desk.",
        f"I left a bag on '{route}' at {hub}. What's the pickup code for the confirmed 12:10 departure's claim tab?",
        f"Find the claim tab's pickup code for the 12:10 confirmed slot of '{route}', assembling at {hub}.",
        f"The carrier is collecting luggage at {hub} for '{route}'. Read its handoff code for the confirmed 12:10 slot.",
        f"I have the departure time for '{route}' from {hub}, confirmed at 12:10. Could you look up the bag pickup code?",
    )[number]
    if number in (0, 3):
        last = Step("outing_carrier_tab", {"tab_label": tag}, {"handoff_code": code})
    else:
        last = Step("outing_claim_tab", {"tab_label": claim}, {"pickup_code": code})
    return Task(
        f"precision-outing-case-{number}",
        prompt,
        (
            Step("outing_departure_slots", {"hub": hub, "route": route}, {"slots": slots}),
            Step("outing_luggage_desk_refs", {"slot": run}, {"claim_tab": claim, "carrier_tab": tag}),
            last,
        ),
        code,
        tools,
    )


def _dumpling_table(number: int, code: str) -> Task:
    hall = ("Marble Test Hall", "Waxleaf Social Room", "Little Gable Hall", "Inkberry Room", "Tile & Teak Hall")[
        number
    ]
    dinner = ("Parcel Supper", "One Pot Night", "Chive Dumpling Table", "Steam Feast", "Five Fillings Dinner")[
        number
    ] + " (round 2)"
    service = f"SV-{837 + number}/F2"
    tray = f"Tray ticket #{2061 + number}/02 (hot side)"
    return_slip = f"Tray ticket #{2061 + number}/02 (return side)"
    tools = (
        tool(
            "dumpling_hall_course_runs",
            "List meal services for one named supper.",
            hall="Hall name",
            dinner="Exact dinner programme label",
        ),
        tool(
            "dumpling_course_tray_links",
            "Read the linked hot-side and return-side tickets for one service.",
            service_ref="Service reference",
        ),
        tool(
            "dumpling_hot_tray_ticket",
            "Read the hot tray release code on a service's ticket.",
            tray_ticket="Complete hot-side ticket label",
        ),
        tool(
            "dumpling_return_tray_ticket",
            "Read the tray return code recorded on the back ticket.",
            tray_ticket="Complete return-side ticket label",
        ),
    )
    service_records = _rotate(
        [
            {"line": "Family Table", "state": "checked in", "service_ref": service},
            {"line": "Family Table", "state": "waitlisted", "service_ref": f"SV-{837 + number}/W2"},
            {"line": "Study Table", "state": "checked in", "service_ref": f"SV-{837 + number}/S2"},
        ],
        number,
    )
    prompt = (
        f"For '{dinner}' in {hall}, what's the hot tray release code for the checked-in Family Table service?",
        f"The Family Table has checked in for '{dinner}' at {hall}. Please get its hot-side tray's release code.",
        f"At {hall}, look up the hot tray release code on the checked-in Family Table service for '{dinner}'.",
        f"We can serve the Family Table at {hall} now. Find the hot tray release code from its checked-in service for '{dinner}'.",
        f"At {hall}, I need the return code from the checked-in Family Table service of '{dinner}'.",
    )[number]
    if number == 4:
        last = Step("dumpling_return_tray_ticket", {"tray_ticket": return_slip}, {"return_code": code})
    else:
        last = Step("dumpling_hot_tray_ticket", {"tray_ticket": tray}, {"release_code": code})
    return Task(
        f"precision-dumpling-table-{number}",
        prompt,
        (
            Step("dumpling_hall_course_runs", {"hall": hall, "dinner": dinner}, {"service_records": service_records}),
            Step(
                "dumpling_course_tray_links", {"service_ref": service}, {"hot_side": tray, "return_side": return_slip}
            ),
            last,
        ),
        code,
        tools,
    )


def _parade_access(number: int, code: str) -> Task:
    zone = ("Cobbles Corner", "Loop Square", "Zinnia Lane", "Fallow Market", "Hill Paving", "Thorn North")[number]
    viewing_label = f"Open Procession {number + 9} (quiet section)"
    seat = f"PS{750 + number}/SA"
    help_ref = f"PS{750 + number}/HX"
    tools = (
        tool(
            "parade_viewing_seat_tag",
            "Read the reserved viewing seat's entry code.",
            viewing_zone="Zone name",
            seat_tag="Seat tag",
        ),
        tool(
            "parade_help_window_index",
            "Find aid window records for a named procession.",
            viewing_zone="Zone name",
            procession="Exact procession label",
        ),
        tool("parade_help_window_pass", "Read the window assistant's check-in code.", window_ref="Window reference"),
    )
    if number < 3:
        prompt = (
            f"For seat tag {seat} in {zone}, what's the viewing entry code? The help desk gave me window {help_ref}."
        )
        steps = (Step("parade_viewing_seat_tag", {"viewing_zone": zone, "seat_tag": seat}, {"entry_code": code}),)
    else:
        prompt = f"What's the check-in code for the open help window for '{viewing_label}' in {zone}?"
        records = [
            {"state": "closed", "window_ref": f"PS{750 + number}/HA"},
            {"state": "open", "window_ref": help_ref},
        ]
        steps = (
            Step(
                "parade_help_window_index",
                {"viewing_zone": zone, "procession": viewing_label},
                {"windows": _rotate(records, number)},
            ),
            Step("parade_help_window_pass", {"window_ref": help_ref}, {"checkin_code": code}),
        )
    return Task(f"precision-dev-parade-{number}", prompt, steps, code, tools)


def _choir_programme(number: int, code: str) -> Task:
    series = ("Night Air", "Candlewarm", "Wedding Songs", "Dawns", "Ferry Hymns", "Late Trains")[
        number
    ] + " / winter edition"
    publisher = (
        "Hill House Press",
        "Yarrow Broadsheets",
        "Riverside Chorus",
        "Sparrow Letterpress",
        "Kettle Imprint",
        "Fawn Papers",
    )[number]
    book = f"CHORAL-{410 + number}/MP"
    permission = f"CHORAL-{410 + number}/CR"
    tools = (
        tool(
            "choir_series_release_list",
            "Find publication releases for a named choir series at an imprint.",
            publisher="Publishing imprint",
            series_name="Full series title",
        ),
        tool(
            "choir_music_booklet_print", "Read the print code for the released booklet.", booklet="Booklet reference"
        ),
        tool(
            "choir_song_permission_card",
            "Read the rights approval code on an arrangement permission card.",
            permission_ref="Permission card reference",
        ),
    )
    releases = _rotate(
        [
            {"release": 3, "status": "issued", "booklet": book, "permission": permission},
            {
                "release": 4,
                "status": "draft",
                "booklet": f"CHORAL-{410 + number}/MD",
                "permission": f"CHORAL-{410 + number}/CD",
            },
            {
                "release": 2,
                "status": "issued",
                "booklet": f"CHORAL-{410 + number}/MA",
                "permission": f"CHORAL-{410 + number}/CA",
            },
        ],
        number,
    )
    if number % 2:
        prompt = f"Give me the rights approval code for '{series}' from {publisher}, using the latest issued release."
        last = Step("choir_song_permission_card", {"permission_ref": permission}, {"rights_approval_code": code})
    else:
        prompt = f"Need the booklet print code for the latest issued release of '{series}' at {publisher}."
        last = Step("choir_music_booklet_print", {"booklet": book}, {"print_code": code})
    first = Step("choir_series_release_list", {"publisher": publisher, "series_name": series}, {"releases": releases})
    return Task(f"precision-dev-choir-{number}", prompt, (first, last), code, tools)


def _garden_picnic(number: int, code: str) -> Task:
    park = (
        "Woodfern Common",
        "Littoral Grove",
        "Brass Finch Park",
        "Heathbank",
        "Sugar Pine Garden",
        "Junco Commons",
    )[number]
    site = f"Sheltered tables / Loop {number + 8}"
    slot = f"PIC-{565 + number}/A1"
    key_tag = f"Pavilion pass: {number + 60}/L"
    provision_tag = f"Pavilion pass: {number + 60}/L-ret"
    tools = (
        tool(
            "picnic_table_time_windows",
            "List booking windows for a picnic site.",
            park="Park name",
            picnic_site="Exact site label",
        ),
        tool(
            "picnic_window_pass_links",
            "Find access and gear return passes for a window.",
            window_ref="Booking window reference",
        ),
        tool(
            "picnic_pavilion_key_slip",
            "Read the pavilion entry code on its access pass.",
            slip_label="Access pass label",
        ),
        tool(
            "picnic_gear_return_slip",
            "Read the picnic gear return code on its linked pass.",
            slip_label="Gear return pass label",
        ),
    )
    windows = _rotate(
        [
            {"time": "10:30", "status": "confirmed", "window_ref": slot},
            {"time": "10:30", "status": "tentative", "window_ref": f"PIC-{565 + number}/A2"},
            {"time": "15:00", "status": "confirmed", "window_ref": f"PIC-{565 + number}/P1"},
        ],
        number,
    )
    if number in (2, 5):
        prompt = f"At {park}, get the gear return code for '{site}' using the confirmed 10:30 picnic window."
        last = Step("picnic_gear_return_slip", {"slip_label": provision_tag}, {"return_code": code})
    else:
        prompt = f"What's the pavilion entry code for the confirmed 10:30 window for '{site}' at {park}?"
        last = Step("picnic_pavilion_key_slip", {"slip_label": key_tag}, {"entry_code": code})
    return Task(
        f"precision-dev-picnic-{number}",
        prompt,
        (
            Step("picnic_table_time_windows", {"park": park, "picnic_site": site}, {"windows": windows}),
            Step(
                "picnic_window_pass_links",
                {"window_ref": slot},
                {"access_pass": key_tag, "return_pass": provision_tag},
            ),
            last,
        ),
        code,
        tools,
    )


def _noodle_pickup(number: int, code: str) -> Task:
    restaurant = (
        "Low Cedar Noodles",
        "Broadleaf Canteen",
        "Evening Spoon",
        "Rice Door",
        "Parallel Chopsticks",
        "Merry Bowl",
    )[number]
    dish = ("Sesame Thin", "Seaweed Cup", "Cold Buckwheat", "Long Spring", "Lotus Root", "Five Peas")[
        number
    ] + " (takeaway)"
    tray = f"BX-{8010 + number}/P"
    docket = f"BX-{8010 + number}/D"
    tools = (
        tool(
            "noodle_takeaway_tray_index",
            "Find trays listed for a named takeaway dish.",
            canteen="Canteen name",
            dish="Exact dish title",
        ),
        tool("noodle_takeaway_tray_label", "Read the pickup code on a tray label.", tray_ref="Tray reference"),
        tool(
            "noodle_canteen_restock_docket",
            "Read the stockroom code on a restock docket.",
            docket="Restock docket reference",
        ),
    )
    if number in (1, 4):
        prompt = f"What stockroom code is on restock docket {docket} for {restaurant}? Tray {tray} is for a pickup."
        steps = (Step("noodle_canteen_restock_docket", {"docket": docket}, {"stockroom_code": code}),)
    else:
        prompt = f"Which pickup code is printed for the sealed tray of '{dish}' at {restaurant}?"
        rows = [
            {"condition": "sealed", "tray_ref": tray, "restock_docket": docket},
            {"condition": "returned", "tray_ref": f"BX-{8010 + number}/R", "restock_docket": f"BX-{8010 + number}/K"},
        ]
        steps = (
            Step(
                "noodle_takeaway_tray_index", {"canteen": restaurant, "dish": dish}, {"trays": _rotate(rows, number)}
            ),
            Step("noodle_takeaway_tray_label", {"tray_ref": tray}, {"pickup_code": code}),
        )
    return Task(f"precision-dev-noodles-{number}", prompt, steps, code, tools)


def _suite(builders: tuple[Callable[[int, str], Task], ...], size: int, seed: int, prefix: str) -> list[Task]:
    rng = Random(seed)
    codes = iter(rng.sample(range(0x10000, 0x100000), len(builders) * size))
    cases = []
    for build in builders:
        for number in range(size):
            task = build(number, f"{prefix}-{next(codes):05X}")
            assert task.tools is not None
            cases.append(replace(task, tools=tuple(rng.sample(task.tools, len(task.tools)))))
    rng.shuffle(cases)
    return cases


def precision_dev_tasks() -> list[Task]:
    """Return 24 development cases for choosing a checkpoint."""
    return _suite((_parade_access, _choir_programme, _garden_picnic, _noodle_pickup), 6, 761009, "PD")


def precision_holdout_tasks() -> list[Task]:
    """Return 40 blind cases in their frozen evaluation order."""
    return _suite(
        (
            _surtitles,
            _incline_boarding,
            _swim_lane,
            _food_fair_counter,
            _courtyard_concert,
            _disc_golf_start,
            _daytrip_luggage,
            _dumpling_table,
        ),
        5,
        839211,
        "PH",
    )


def precision_regression_tasks() -> list[Task]:
    """Return the four exact misses from the previous held-out run."""
    by_name = {task.name: task for task in refinement_holdout_tasks()}
    return [by_name[name] for name in REGRESSION_NAMES]
