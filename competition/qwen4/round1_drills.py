"""Synthetic training prompt generator preserved from the original run."""

from __future__ import annotations

import hashlib
from random import Random

from tool_eval import Step, Task, tool

_SYSTEM = "Use the read-only tools one at a time. Finish with just the requested code."

_RANK_DOMAINS = (
    ("rover", "depot", "bay", "charge_pct", "distance_m", ("highest charge", "lowest charge"), "solar"),
    ("drone", "hangar", "pad", "reserve_pct", "range_m", ("highest reserve", "lowest reserve"), "survey"),
    ("buoy", "pier", "mooring", "voltage_mv", "drift_m", ("highest voltage", "lowest voltage"), "tidal"),
    ("probe", "vault", "rack", "pressure_bar", "offset_m", ("highest pressure", "lowest pressure"), "seismic"),
    ("kiln", "foundry", "hearth", "temp_c", "walk_m", ("highest temperature", "lowest temperature"), "cobalt"),
    ("pump", "station", "manifold", "flow_lpm", "span_m", ("highest flow", "lowest flow"), "filter"),
)

_SITES = (
    "Cedar Point",
    "Ochre Ridge",
    "Tallow Creek",
    "Brampton Weir",
    "Kestrel Cove",
    "Linden Arch",
    "Pebble Reach",
    "Gorse Knoll",
    "Saffron Pier",
    "Wren Hollow",
    "Ashford Lock",
    "Copper Bend",
    "Thistle Bluff",
    "Alder Crossing",
    "Flint Basin",
)

_REPEAT_DOMAINS = (
    ("herbarium", "specimen", "folder"),
    ("lighthouse", "beacon", "logbook"),
    ("observatory", "plate", "ledger"),
    ("glacier", "core", "manifest"),
)

_SPAN_DOMAINS = (
    ("mosaic", "left wing", "right wing", "north alcove", "south alcove"),
    ("tapestry", "upper border", "lower border", "east gallery", "west gallery"),
    ("organ", "upper manual", "lower manual", "swell box", "choir loft"),
    ("sundial", "inner ring", "outer ring", "gnomon base", "plinth edge"),
)


def _code(seed_str: str, salt: str) -> str:
    return hashlib.sha256(f"gwc-rd1|{seed_str}|{salt}".encode()).hexdigest()[:10].upper()


def _shuf(rng: Random, d: dict) -> dict:
    keys = list(d.keys())
    rng.shuffle(keys)
    return {k: d[k] for k in keys}


def build_filter_rank_tasks(n_per_domain: int = 20) -> list[Task]:
    """3-step filter-then-rank chains mimicking exact multi-attribute reasoning failures (0 domain overlap)."""
    tasks: list[Task] = []
    for d_idx, (unit, site_kind, sub, metric, dist_key, labels, kind_tag) in enumerate(_RANK_DOMAINS):
        for i in range(n_per_domain):
            key = f"gwc-rank-{unit}-{i:02d}"
            rng = Random(key)
            zone = f"{_SITES[(d_idx * 3 + i) % len(_SITES)]} Sector {(i % 7) + 1}"
            target_kind = kind_tag if i % 2 == 0 else f"{kind_tag}-aux"
            other_kind = f"{kind_tag}-aux" if i % 2 == 0 else kind_tag
            pick_high = i % 3 != 2  # 2/3 highest, 1/3 lowest
            goal_label = labels[0] if pick_high else labels[1]

            t_sites = f"gwc_{unit}_{site_kind}_directory"
            t_units = f"gwc_{unit}_{sub}_inventory"
            t_clear = f"gwc_{unit}_dispatch_clearance"
            t_distr = f"gwc_{unit}_maintenance_bulletin"

            schemas = [
                tool(t_sites, f"List nearby {site_kind}s in a zone with distance and service type.", zone="Zone name"),
                tool(
                    t_units,
                    f"List {unit} units docked at one {site_kind} with status and {metric}.",
                    **{f"{site_kind}_id": f"{site_kind.title()} ID"},
                ),
                tool(
                    t_clear,
                    f"Read the dispatch clearance code for one {unit} unit.",
                    **{f"{site_kind}_id": f"{site_kind.title()} ID", f"{unit}_id": f"{unit.title()} ID"},
                ),
                tool(t_distr, f"Read general {unit} maintenance bulletins.", zone="Zone name"),
            ]
            rng.shuffle(schemas)

            # Build 4-5 candidate sites: 1 wrong-type closer site, 1 winning nearest matching site, 2 farther matching sites
            dists = sorted(rng.sample(range(45, 950), 5))
            site_rows = []
            # Closer distractor with wrong type (tests filtering before distance!)
            site_rows.append(
                _shuf(
                    rng,
                    {
                        f"{site_kind}_id": _code(key, "site_wrongtype"),
                        "name": f"{_SITES[(i + 1) % len(_SITES)]} {site_kind.title()}",
                        "service_type": other_kind,
                        "active": True,
                        dist_key: dists[0],
                    },
                )
            )
            # Closer distractor that is inactive
            site_rows.append(
                _shuf(
                    rng,
                    {
                        f"{site_kind}_id": _code(key, "site_inactive"),
                        "name": f"{_SITES[(i + 2) % len(_SITES)]} {site_kind.title()}",
                        "service_type": target_kind,
                        "active": False,
                        dist_key: dists[1],
                    },
                )
            )
            # Winning site: nearest active matching service_type
            win_site_id = _code(key, "site_win")
            site_rows.append(
                _shuf(
                    rng,
                    {
                        f"{site_kind}_id": win_site_id,
                        "name": f"{_SITES[(i + 3) % len(_SITES)]} {site_kind.title()}",
                        "service_type": target_kind,
                        "active": True,
                        dist_key: dists[2],
                    },
                )
            )
            # Two farther active matching sites (distractors for distance comparison)
            for k in (3, 4):
                site_rows.append(
                    _shuf(
                        rng,
                        {
                            f"{site_kind}_id": _code(key, f"site_far_{k}"),
                            "name": f"{_SITES[(i + 4 + k) % len(_SITES)]} {site_kind.title()}",
                            "service_type": target_kind,
                            "active": True,
                            dist_key: dists[k],
                        },
                    )
                )
            rng.shuffle(site_rows)

            # Build 5-6 candidate units at win_site_id with close numeric metrics to sharpen comparison!
            vals = sorted(rng.sample(range(18, 99), 6))
            # Put extreme metric on an unavailable unit so model MUST filter status=="ready" first!
            unit_rows = []
            if pick_high:
                unavail_val = vals[-1]
                win_val = vals[-2]
                other_vals = vals[:-2]
            else:
                unavail_val = vals[0]
                win_val = vals[1]
                other_vals = vals[2:]

            unit_rows.append(
                _shuf(
                    rng,
                    {
                        f"{unit}_id": _code(key, "unit_unavail"),
                        "status": "servicing",
                        metric: unavail_val,
                        sub: f"B{(i % 5) + 1}",
                    },
                )
            )
            win_unit_id = _code(key, "unit_win")
            unit_rows.append(
                _shuf(
                    rng,
                    {
                        f"{unit}_id": win_unit_id,
                        "status": "ready",
                        metric: win_val,
                        sub: f"B{(i % 5) + 2}",
                    },
                )
            )
            for j, v in enumerate(other_vals):
                unit_rows.append(
                    _shuf(
                        rng,
                        {
                            f"{unit}_id": _code(key, f"unit_other_{j}"),
                            "status": "ready" if j < 3 else "reserved",
                            metric: v,
                            sub: f"B{(i + j) % 6 + 1}",
                        },
                    )
                )
            rng.shuffle(unit_rows)

            answer = _code(key, "clearance")
            steps = (
                Step(t_sites, {"zone": zone}, {"zone": zone, f"{site_kind}s": site_rows}),
                Step(t_units, {f"{site_kind}_id": win_site_id}, {f"{site_kind}_id": win_site_id, "units": unit_rows}),
                Step(t_clear, {f"{site_kind}_id": win_site_id, f"{unit}_id": win_unit_id}, {"clearance_code": answer}),
            )
            prompt = (
                f"In {zone}, find the nearest active {target_kind} {site_kind}, select the ready {unit} "
                f"with the {goal_label} ({metric}), and return its dispatch clearance code."
            )
            tasks.append(Task(key, prompt, steps, answer, tuple(schemas), _SYSTEM))
    return tasks


def build_repeat_copy_tasks(n_per_domain: int = 20) -> list[Task]:
    """Repeat-lookup + verbatim mixed-case copy tasks attacking the 5/8 repeat-lookup bottleneck."""
    tasks: list[Task] = []
    for d_idx, (dom, item, container) in enumerate(_REPEAT_DOMAINS):
        for i in range(n_per_domain):
            key = f"gwc-repeat-{dom}-{i:02d}"
            rng = Random(key)
            t_idx = f"gwc_{dom}_index"
            t_card = f"gwc_{dom}_card"
            t_note = f"gwc_{dom}_summary"
            schemas = [
                tool(
                    t_idx,
                    f"Look up a {container} entry by exact title and shelf tag.",
                    title="Exact entry title",
                    shelf="Shelf tag",
                ),
                tool(
                    t_card,
                    f"Read a {item} card by exact code and drawer label.",
                    card_code="Card code",
                    drawer="Exact drawer label",
                ),
                tool(t_note, f"Read general {dom} notes.", topic="Topic"),
            ]
            rng.shuffle(schemas)

            # Mix punctuation & casing intentionally so verbatim copying is tested
            title_a = f"{_SITES[(d_idx + i) % len(_SITES)]} – {item.upper()} / Set {i + 1:02d}"
            shelf_a = f"Row {(i % 9) + 1} (North)"
            drawer_1 = f"Drawer {chr(65 + (i % 6))}-{10 + i} / {dom[:4].upper()}"
            drawer_2 = f"Drawer {chr(65 + ((i + 2) % 6))}-{40 + i} / {dom[:4].capitalize()}"
            code_1 = _code(key, "c1")
            code_2 = _code(key, "c2")
            answer = _code(key, "final")

            # Half: index -> card -> card (repeat card lookup!); Half: index -> index -> card (repeat index lookup!)
            if i % 2 == 0:
                steps = (
                    Step(t_idx, {"title": title_a, "shelf": shelf_a}, {"card_code": code_1, "drawer": drawer_1}),
                    Step(
                        t_card,
                        {"card_code": code_1, "drawer": drawer_1},
                        {"status": "forwarded", "next_card_code": code_2, "next_drawer": drawer_2},
                    ),
                    Step(
                        t_card, {"card_code": code_2, "drawer": drawer_2}, {"status": "final", "archive_code": answer}
                    ),
                )
                prompt = (
                    f"Look up {title_a} on {shelf_a} in the {dom} index, read its {item} card, "
                    f"follow any forwarding link to the final card, and give the archive code."
                )
            else:
                title_b = f"{_SITES[(d_idx + i + 3) % len(_SITES)]} – {item.title()} / Annex {i + 1:02d}"
                shelf_b = f"Row {((i + 4) % 9) + 1} (South)"
                steps = (
                    Step(
                        t_idx,
                        {"title": title_a, "shelf": shelf_a},
                        {"relocated_title": title_b, "relocated_shelf": shelf_b},
                    ),
                    Step(t_idx, {"title": title_b, "shelf": shelf_b}, {"card_code": code_1, "drawer": drawer_1}),
                    Step(
                        t_card, {"card_code": code_1, "drawer": drawer_1}, {"status": "final", "archive_code": answer}
                    ),
                )
                prompt = (
                    f"Start in the {dom} index with {title_a} on {shelf_a}; if it relocated, look up the "
                    f"relocated entry in the index, then read its {item} card and return the archive code."
                )
            tasks.append(Task(key, prompt, steps, answer, tuple(schemas), _SYSTEM))
    return tasks


def build_span_and_stop_tasks(n_per_domain: int = 16) -> list[Task]:
    """Matched stop-vs-continue + multi-word literal span tasks."""
    tasks: list[Task] = []
    for d_idx, (dom, p1, p2, p3, p4) in enumerate(_SPAN_DOMAINS):
        places = (p1, p2, p3, p4)
        for i in range(n_per_domain):
            key = f"gwc-span-{dom}-{i:02d}"
            rng = Random(key)
            t_loc = f"gwc_{dom}_placement"
            t_ver = f"gwc_{dom}_audit_tag"
            schemas = [
                tool(
                    t_loc,
                    f"Look up a {dom} record by gallery, section, and title.",
                    gallery="Gallery name",
                    section="Exact multi-word section",
                    title="Piece title",
                ),
                tool(
                    t_ver,
                    f"Fetch the sealed audit code for a {dom} inspection ID.",
                    inspection_id="Inspection ID",
                    section="Exact multi-word section",
                ),
            ]
            rng.shuffle(schemas)
            gal = _SITES[(d_idx * 4 + i) % len(_SITES)]
            sec = places[(i + d_idx) % 4]
            title = f"Study {i + 1:02d}: {dom.title()} ({'Early' if i % 2 == 0 else 'Late'})"
            insp_id = _code(key, "insp")
            direct_code = _code(key, "direct")
            sealed_code = _code(key, "sealed")

            # Matched pair: even i stops at step 1, odd i continues to step 2!
            if i % 2 == 0:
                steps = (
                    Step(
                        t_loc,
                        {"gallery": gal, "section": sec, "title": title},
                        {"status": "verified", "verified_code": direct_code, "inspection_id": insp_id},
                    ),
                )
                answer = direct_code
                prompt = (
                    f"For {title} in {gal} ({sec}), check its {dom} placement. If status is verified, "
                    f"return the verified code immediately; otherwise fetch the sealed audit code."
                )
            else:
                steps = (
                    Step(
                        t_loc,
                        {"gallery": gal, "section": sec, "title": title},
                        {"status": "pending_seal", "draft_code": direct_code, "inspection_id": insp_id},
                    ),
                    Step(t_ver, {"inspection_id": insp_id, "section": sec}, {"sealed_code": sealed_code}),
                )
                answer = sealed_code
                prompt = (
                    f"For {title} in {gal} ({sec}), check its {dom} placement. If status is verified, "
                    f"return the verified code immediately; otherwise fetch the sealed audit code."
                )
            tasks.append(Task(key, prompt, steps, answer, tuple(schemas), _SYSTEM))
    return tasks


def all_grpo_tasks() -> list[Task]:
    tasks = build_filter_rank_tasks(20) + build_repeat_copy_tasks(20) + build_span_and_stop_tasks(16)
    Random(20261209).shuffle(tasks)
    return tasks
