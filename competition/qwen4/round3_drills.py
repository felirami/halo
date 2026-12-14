"""Synthetic training prompt generator preserved from the original run."""

from __future__ import annotations

import json
import re
import string
from random import Random

from tool_eval import tool


def normalize_fact(s: str) -> str:
    return " ".join(
        re.sub(
            r"\b(a|an|the)\b",
            " ",
            s.casefold().translate(str.maketrans("", "", string.punctuation)),
        ).split()
    )


# 160 strictly disjoint short-answer factual Q&A items across 12 categories.
# Every entity and question is verified by `audit_separation()` against PopQA/320, dev_facts/96,
# blind_facts/40, and MMLU/240.
_RAW_FACTS: list[tuple[str, str, str, list[str]]] = [
    # --- author (16) ---
    (
        "author",
        "Who is the author of Crime and Punishment?",
        "Fyodor Dostoevsky",
        ["Fyodor Dostoevsky", "Dostoevsky", "Fyodor Dostoyevsky", "Dostoyevsky"],
    ),
    ("author", "Who is the author of Pride and Prejudice?", "Jane Austen", ["Jane Austen", "Austen"]),
    ("author", "Who is the author of Moby-Dick?", "Herman Melville", ["Herman Melville", "Melville"]),
    ("author", "Who is the author of Don Quixote?", "Miguel de Cervantes", ["Miguel de Cervantes", "Cervantes"]),
    (
        "author",
        "Who is the author of The Great Gatsby?",
        "F. Scott Fitzgerald",
        ["F. Scott Fitzgerald", "Scott Fitzgerald", "Fitzgerald"],
    ),
    ("author", "Who is the author of Frankenstein?", "Mary Shelley", ["Mary Shelley", "Shelley"]),
    ("author", "Who is the author of Anna Karenina?", "Leo Tolstoy", ["Leo Tolstoy", "Tolstoy"]),
    ("author", "Who is the author of The Stranger?", "Albert Camus", ["Albert Camus", "Camus"]),
    ("author", "Who is the author of Invisible Man?", "Ralph Ellison", ["Ralph Ellison", "Ellison"]),
    ("author", "Who is the author of Beloved?", "Toni Morrison", ["Toni Morrison", "Morrison"]),
    ("author", "Who is the author of Middlemarch?", "George Eliot", ["George Eliot", "Mary Ann Evans"]),
    ("author", "Who is the author of The Metamorphosis?", "Franz Kafka", ["Franz Kafka", "Kafka"]),
    ("author", "Who is the author of Things Fall Apart?", "Chinua Achebe", ["Chinua Achebe", "Achebe"]),
    ("author", "Who is the author of Midnight's Children?", "Salman Rushdie", ["Salman Rushdie", "Rushdie"]),
    ("author", "Who is the author of The Name of the Rose?", "Umberto Eco", ["Umberto Eco", "Eco"]),
    ("author", "Who is the author of The Handmaid's Tale?", "Margaret Atwood", ["Margaret Atwood", "Atwood"]),
    # --- director (16) ---
    ("director", "Who was the director of Seven Samurai?", "Akira Kurosawa", ["Akira Kurosawa", "Kurosawa"]),
    ("director", "Who was the director of Citizen Kane?", "Orson Welles", ["Orson Welles", "Welles"]),
    ("director", "Who was the director of Vertigo?", "Alfred Hitchcock", ["Alfred Hitchcock", "Hitchcock"]),
    ("director", "Who was the director of Spirited Away?", "Hayao Miyazaki", ["Hayao Miyazaki", "Miyazaki"]),
    ("director", "Who was the director of Parasite?", "Bong Joon-ho", ["Bong Joon-ho", "Bong Joon Ho"]),
    ("director", "Who was the director of 2001: A Space Odyssey?", "Stanley Kubrick", ["Stanley Kubrick", "Kubrick"]),
    ("director", "Who was the director of The Seventh Seal?", "Ingmar Bergman", ["Ingmar Bergman", "Bergman"]),
    ("director", "Who was the director of La Dolce Vita?", "Federico Fellini", ["Federico Fellini", "Fellini"]),
    ("director", "Who was the director of Stalker?", "Andrei Tarkovsky", ["Andrei Tarkovsky", "Tarkovsky"]),
    ("director", "Who was the director of Schindler's List?", "Steven Spielberg", ["Steven Spielberg", "Spielberg"]),
    ("director", "Who was the director of Taxi Driver?", "Martin Scorsese", ["Martin Scorsese", "Scorsese"]),
    ("director", "Who was the director of In the Mood for Love?", "Wong Kar-wai", ["Wong Kar-wai", "Wong Kar Wai"]),
    ("director", "Who was the director of Pan's Labyrinth?", "Guillermo del Toro", ["Guillermo del Toro", "del Toro"]),
    ("director", "Who was the director of Mulholland Drive?", "David Lynch", ["David Lynch", "Lynch"]),
    ("director", "Who was the director of Bicycle Thieves?", "Vittorio De Sica", ["Vittorio De Sica", "De Sica"]),
    ("director", "Who was the director of Pather Panchali?", "Satyajit Ray", ["Satyajit Ray", "Ray"]),
    # --- composer (14) ---
    ("composer", "Who was the composer of The Four Seasons?", "Antonio Vivaldi", ["Antonio Vivaldi", "Vivaldi"]),
    (
        "composer",
        "Who was the composer of Swan Lake?",
        "Pyotr Ilyich Tchaikovsky",
        ["Pyotr Ilyich Tchaikovsky", "Tchaikovsky", "Peter Ilyich Tchaikovsky"],
    ),
    (
        "composer",
        "Who was the composer of The Magic Flute?",
        "Wolfgang Amadeus Mozart",
        ["Wolfgang Amadeus Mozart", "Mozart"],
    ),
    ("composer", "Who was the composer of The Rite of Spring?", "Igor Stravinsky", ["Igor Stravinsky", "Stravinsky"]),
    ("composer", "Who was the composer of Bolero?", "Maurice Ravel", ["Maurice Ravel", "Ravel"]),
    ("composer", "Who was the composer of Clair de Lune?", "Claude Debussy", ["Claude Debussy", "Debussy"]),
    ("composer", "Who was the composer of Messiah?", "George Frideric Handel", ["George Frideric Handel", "Handel"]),
    ("composer", "Who was the composer of Carmen?", "Georges Bizet", ["Georges Bizet", "Bizet"]),
    ("composer", "Who was the composer of The Planets?", "Gustav Holst", ["Gustav Holst", "Holst"]),
    (
        "composer",
        "Who was the composer of New World Symphony?",
        "Antonin Dvorak",
        ["Antonin Dvorak", "Antonín Dvořák", "Dvorak", "Dvořák"],
    ),
    ("composer", "Who was the composer of Rhapsody in Blue?", "George Gershwin", ["George Gershwin", "Gershwin"]),
    ("composer", "Who was the composer of Finlandia?", "Jean Sibelius", ["Jean Sibelius", "Sibelius"]),
    ("composer", "Who was the composer of Tosca?", "Giacomo Puccini", ["Giacomo Puccini", "Puccini"]),
    ("composer", "Who was the composer of Peer Gynt?", "Edvard Grieg", ["Edvard Grieg", "Grieg"]),
    # --- capital (14) ---
    ("capital", "What is the capital of Norway?", "Oslo", ["Oslo"]),
    ("capital", "What is the capital of Peru?", "Lima", ["Lima"]),
    ("capital", "What is the capital of Kenya?", "Nairobi", ["Nairobi"]),
    ("capital", "What is the capital of Iceland?", "Reykjavik", ["Reykjavik", "Reykjavík"]),
    ("capital", "What is the capital of Thailand?", "Bangkok", ["Bangkok"]),
    ("capital", "What is the capital of Vietnam?", "Hanoi", ["Hanoi"]),
    ("capital", "What is the capital of Hungary?", "Budapest", ["Budapest"]),
    ("capital", "What is the capital of Chile?", "Santiago", ["Santiago"]),
    ("capital", "What is the capital of Romania?", "Bucharest", ["Bucharest"]),
    ("capital", "What is the capital of Colombia?", "Bogota", ["Bogota", "Bogotá"]),
    ("capital", "What is the capital of Ethiopia?", "Addis Ababa", ["Addis Ababa"]),
    # --- country (14) ---
    ("country", "What country is the city of Kyoto in?", "Japan", ["Japan"]),
    ("country", "What country is the city of Krakow in?", "Poland", ["Poland"]),
    ("country", "What country is the city of Gothenburg in?", "Sweden", ["Sweden"]),
    ("country", "What country is the city of Antwerp in?", "Belgium", ["Belgium"]),
    ("country", "What country is the city of Thessaloniki in?", "Greece", ["Greece"]),
    ("country", "What country is the city of Chiang Mai in?", "Thailand", ["Thailand"]),
    ("country", "What country is the city of Valparaiso in?", "Chile", ["Chile"]),
    ("country", "What country is the city of Dubrovnik in?", "Croatia", ["Croatia"]),
    ("country", "What country is the city of Salzburg in?", "Austria", ["Austria"]),
    ("country", "What country is the city of Guadalajara in?", "Mexico", ["Mexico"]),
    ("country", "What country is the city of Bergen in?", "Norway", ["Norway"]),
    ("country", "What country is the city of Busan in?", "South Korea", ["South Korea", "Republic of Korea"]),
    ("country", "What country is the city of Cork in?", "Ireland", ["Ireland", "Republic of Ireland"]),
    # --- place_of_birth (14) ---
    ("place_of_birth", "Where was Pablo Picasso born?", "Malaga", ["Malaga", "Málaga", "Malaga, Spain"]),
    ("place_of_birth", "Where was Albert Einstein born?", "Ulm", ["Ulm", "Ulm, Germany"]),
    ("place_of_birth", "Where was Nikola Tesla born?", "Smiljan", ["Smiljan"]),
    ("place_of_birth", "Where was Frida Kahlo born?", "Coyoacan", ["Coyoacan", "Coyoacán", "Mexico City"]),
    ("place_of_birth", "Where was Ludwig van Beethoven born?", "Bonn", ["Bonn", "Bonn, Germany"]),
    ("place_of_birth", "Where was Galileo Galilei born?", "Pisa", ["Pisa", "Pisa, Italy"]),
    ("place_of_birth", "Where was Isaac Newton born?", "Woolsthorpe", ["Woolsthorpe", "Woolsthorpe-by-Colsterworth"]),
    ("place_of_birth", "Where was Charles Darwin born?", "Shrewsbury", ["Shrewsbury"]),
    ("place_of_birth", "Where was William Shakespeare born?", "Stratford-upon-Avon", ["Stratford-upon-Avon"]),
    ("place_of_birth", "Where was Wolfgang Amadeus Mozart born?", "Salzburg", ["Salzburg"]),
    ("place_of_birth", "Where was Napoleon Bonaparte born?", "Ajaccio", ["Ajaccio", "Corsica"]),
    ("place_of_birth", "Where was Leonardo da Vinci born?", "Vinci", ["Vinci", "Anchiano"]),
    ("place_of_birth", "Where was Ada Lovelace born?", "London", ["London"]),
    ("place_of_birth", "Where was Alan Turing born?", "London", ["London"]),
    # --- sport (14) ---
    ("sport", "What sport does Serena Williams play?", "tennis", ["tennis"]),
    ("sport", "What sport does Lionel Messi play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Michael Jordan play?", "basketball", ["basketball"]),
    ("sport", "What sport does Wayne Gretzky play?", "ice hockey", ["ice hockey", "hockey"]),
    ("sport", "What sport does Sachin Tendulkar play?", "cricket", ["cricket"]),
    ("sport", "What sport does Tiger Woods play?", "golf", ["golf"]),
    ("sport", "What sport does Usain Bolt compete in?", "athletics", ["athletics", "track and field", "sprinting"]),
    ("sport", "What sport does Michael Phelps compete in?", "swimming", ["swimming"]),
    ("sport", "What sport does Simone Biles compete in?", "gymnastics", ["gymnastics", "artistic gymnastics"]),
    (
        "sport",
        "What sport does Ayrton Senna compete in?",
        "Formula One",
        ["Formula One", "auto racing", "motorsport", "F1"],
    ),
    ("sport", "What sport does Magnus Carlsen play?", "chess", ["chess"]),
    ("sport", "What sport does Babe Ruth play?", "baseball", ["baseball"]),
    ("sport", "What sport does Muhammad Ali compete in?", "boxing", ["boxing"]),
    ("sport", "What sport does Pelé play?", "football", ["football", "association football", "soccer"]),
    # --- occupation (16) ---
    ("occupation", "What is Zaha Hadid's occupation?", "architect", ["architect"]),
    (
        "occupation",
        "What is Rosalind Franklin's occupation?",
        "chemist",
        ["chemist", "biophysicist", "crystallographer", "scientist"],
    ),
    ("occupation", "What is Ansel Adams's occupation?", "photographer", ["photographer"]),
    ("occupation", "What is Auguste Rodin's occupation?", "sculptor", ["sculptor"]),
    (
        "occupation",
        "What is Rachel Carson's occupation?",
        "marine biologist",
        ["marine biologist", "biologist", "author", "writer"],
    ),
    (
        "occupation",
        "What is Grace Hopper's occupation?",
        "computer scientist",
        ["computer scientist", "mathematician", "rear admiral"],
    ),
    ("occupation", "What is Srinivasa Ramanujan's occupation?", "mathematician", ["mathematician"]),
    ("occupation", "What is Enrico Fermi's occupation?", "physicist", ["physicist"]),
    ("occupation", "What is Florence Nightingale's occupation?", "nurse", ["nurse", "statistician"]),
    (
        "occupation",
        "What is Alexander Fleming's occupation?",
        "microbiologist",
        ["microbiologist", "bacteriologist", "physician", "biologist"],
    ),
    ("occupation", "What is Frank Lloyd Wright's occupation?", "architect", ["architect"]),
    ("occupation", "What is Richard Feynman's occupation?", "physicist", ["physicist"]),
    (
        "occupation",
        "What is Carl Sagan's occupation?",
        "astronomer",
        ["astronomer", "astrophysicist", "planetary scientist"],
    ),
    (
        "occupation",
        "What is Jane Goodall's occupation?",
        "primatologist",
        ["primatologist", "ethologist", "anthropologist"],
    ),
    ("occupation", "What is Maya Angelou's occupation?", "poet", ["poet", "author", "writer"]),
    ("occupation", "What is Yo-Yo Ma's occupation?", "cellist", ["cellist", "musician"]),
    # --- genre (12) ---
    ("genre", "What genre is Kind of Blue by Miles Davis?", "jazz", ["jazz", "modal jazz"]),
    ("genre", "What genre is Neuromancer by William Gibson?", "cyberpunk", ["cyberpunk", "science fiction"]),
    ("genre", "What genre is The Godfather?", "crime", ["crime", "crime film", "drama", "gangster"]),
    ("genre", "What genre is Blade Runner?", "science fiction", ["science fiction", "sci-fi", "neo-noir"]),
    ("genre", "What genre is The Shining?", "horror", ["horror", "psychological horror"]),
    ("genre", "What genre is The Lord of the Rings?", "fantasy", ["fantasy", "high fantasy"]),
    ("genre", "What genre is Abbey Road by The Beatles?", "rock", ["rock", "pop rock"]),
    ("genre", "What genre is Illmatic by Nas?", "hip hop", ["hip hop", "hip-hop", "rap"]),
    ("genre", "What genre is A Night at the Opera by Queen?", "rock", ["rock", "progressive rock", "hard rock"]),
    ("genre", "What genre is Macbeth?", "tragedy", ["tragedy", "drama"]),
    ("genre", "What genre is The Importance of Being Earnest?", "comedy", ["comedy", "satire"]),
    # --- science (12) ---
    ("science", "What is the chemical symbol for silver?", "Ag", ["Ag"]),
    ("science", "What is the chemical symbol for potassium?", "K", ["K"]),
    ("science", "What is the chemical symbol for mercury?", "Hg", ["Hg"]),
    ("science", "What is the chemical symbol for iron?", "Fe", ["Fe"]),
    ("science", "What is the SI unit of frequency?", "hertz", ["hertz", "Hz"]),
    ("science", "What is the SI unit of pressure?", "pascal", ["pascal", "Pa"]),
    ("science", "What is the SI unit of electrical resistance?", "ohm", ["ohm"]),
    (
        "science",
        "What organelle is known as the powerhouse of the cell?",
        "mitochondrion",
        ["mitochondrion", "mitochondria"],
    ),
    ("science", "What is the closest planet to the Sun?", "Mercury", ["Mercury"]),
    ("science", "What is the study of fungi called?", "mycology", ["mycology"]),
    (
        "science",
        "What blood type is known as the universal donor for red blood cells?",
        "O negative",
        ["O negative", "O-", "O"],
    ),
    ("science", "What particle in an atom carries a negative electric charge?", "electron", ["electron"]),
    # --- history (12) ---
    ("history", "In what year did the French Revolution begin?", "1789", ["1789"]),
    (
        "history",
        "Which ancient civilization built the Parthenon?",
        "Ancient Greece",
        ["Ancient Greece", "Greece", "Greeks", "Athenians", "Athens"],
    ),
    (
        "history",
        "Which explorer led the first expedition to circumnavigate the Earth starting in 1519?",
        "Ferdinand Magellan",
        ["Ferdinand Magellan", "Magellan"],
    ),
    ("history", "Which ancient writing system used wedge-shaped marks on clay tablets?", "cuneiform", ["cuneiform"]),
    (
        "history",
        "Who was the Roman general who crossed the Rubicon in 49 BC?",
        "Julius Caesar",
        ["Julius Caesar", "Caesar"],
    ),
    (
        "history",
        "Which trade network connected East Asia with the Mediterranean world in antiquity?",
        "Silk Road",
        ["Silk Road"],
    ),
    (
        "history",
        "Who was the leader of the Indian independence movement known for nonviolent resistance?",
        "Mahatma Gandhi",
        ["Mahatma Gandhi", "Mohandas Gandhi", "Gandhi"],
    ),
    ("history", "In what year did the RMS Titanic sink?", "1912", ["1912"]),
    (
        "history",
        "Which empire built the Hagia Sophia in the sixth century?",
        "Byzantine Empire",
        ["Byzantine Empire", "Eastern Roman Empire", "Byzantines"],
    ),
    ("history", "Who developed the smallpox vaccine in 1796?", "Edward Jenner", ["Edward Jenner", "Jenner"]),
    ("history", "Who was the ancient Greek philosopher who taught Alexander the Great?", "Aristotle", ["Aristotle"]),
    # --- geography (12) ---
    ("geography", "What is the longest river in South America?", "Amazon River", ["Amazon River", "Amazon"]),
    (
        "geography",
        "What is the highest mountain in Africa?",
        "Mount Kilimanjaro",
        ["Mount Kilimanjaro", "Kilimanjaro"],
    ),
    ("geography", "Which ocean is the largest on Earth?", "Pacific Ocean", ["Pacific Ocean", "Pacific"]),
    ("geography", "What is the largest island in the world?", "Greenland", ["Greenland"]),
    (
        "geography",
        "Which mountain range runs along the western coast of South America?",
        "Andes",
        ["Andes", "Andes Mountains"],
    ),
    ("geography", "Which desert covers much of northern Africa?", "Sahara", ["Sahara", "Sahara Desert"]),
    ("geography", "Which canal connects the Mediterranean Sea to the Red Sea?", "Suez Canal", ["Suez Canal"]),
    ("geography", "Which river flows through Cairo?", "Nile", ["Nile", "Nile River"]),
    (
        "geography",
        "What is the smallest country in the world by land area?",
        "Vatican City",
        ["Vatican City", "Vatican"],
    ),
    (
        "geography",
        "Which waterfall lies on the border between Zambia and Zimbabwe?",
        "Victoria Falls",
        ["Victoria Falls"],
    ),
    (
        "geography",
        "Which peninsula contains both Spain and Portugal?",
        "Iberian Peninsula",
        ["Iberian Peninsula", "Iberia"],
    ),
    (
        "geography",
        "What is the largest freshwater lake by surface area in the world?",
        "Lake Superior",
        ["Lake Superior", "Superior"],
    ),
]


def build_fact_prompts() -> list[dict]:
    assert len(_RAW_FACTS) == 160, len(_RAW_FACTS)
    items = []
    for idx, (cat, q, gold, aliases) in enumerate(_RAW_FACTS, 1):
        items.append(
            {
                "task_id": f"fact3_{cat}_{idx:03d}",
                "category": cat,
                "question": q,
                "prompt_text": f"{q}\n\nReply with just the short answer.",
                "gold": gold,
                "aliases": aliases,
            }
        )
    return items


# --- Part B: 64 brand-new `gwc3_*` long-session + bare-code anti-wrapper tool tasks ---
_SYSTEM = "Use the read-only tools one at a time. Finish with just the requested code."

_DOMAINS_V3 = (
    ("dyehouse", "vat", "batch", "margin_code"),
    ("cooperage", "stave", "cask", "filing_code"),
    ("bindery", "folio", "quire", "ledger_code"),
    ("chandlery", "kettle", "wick", "vault_tag"),
    ("smeltery", "hearth", "billet", "parcel_code"),
    ("fullery", "trough", "bolt", "beacon_id"),
    ("glaziery", "kiln", "sheet", "batch_token"),
    ("wheelwright", "hub", "spoke", "clearance_code"),
)

_SITES_V3 = (
    "Alder Quay",
    "Bramble Ford",
    "Cairn Basin",
    "Dovecote Reach",
    "Elmhurst Lock",
    "Fennel Cove",
    "Gorse Point",
    "Hawthorn Pier",
    "Ivybridge Weir",
    "Juniper Bend",
    "Kestrel Bluff",
    "Linden Wharf",
    "Marigold Arch",
    "Nettle Hollow",
    "Oakhaven Ridge",
    "Peatfield Crossing",
)


def _weird_code(rng: Random) -> str:
    c1 = rng.choice("abcdefghjkmnpqrstuvwxyz") + rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
    num = f"{rng.randint(100, 999)}"
    c2 = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") + rng.choice("abcdefghjkmnpqrstuvwxyz")
    sep1 = rng.choice(("-", "_", ":"))
    sep2 = rng.choice(("/", "-", "."))
    return f"{c1}{sep1}{num}{sep2}{c2}"


def _tcall(name: str, args: dict, cid: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        ],
    }


def _tresp(name: str, cid: str, payload: dict) -> dict:
    return {
        "role": "tool",
        "tool_call_id": cid,
        "name": name,
        "content": json.dumps(payload, ensure_ascii=False),
    }


def _ans(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _make_prior_session_task(
    rng: Random, dom_tuple: tuple[str, str, str, str], tag: str
) -> tuple[list[dict], list[dict]]:
    dom, a, b, field = dom_tuple
    t1 = f"gwc3_{dom}_{a}_list"
    t2 = f"gwc3_{dom}_{b}_code"
    label = field.replace("_", " ")
    schemas = [
        tool(t1, f"List {a} records in a {dom} sector.", sector="Sector name"),
        tool(t2, f"Fetch the {label} for one {b}.", **{f"{b}_id": f"{b.title()} ID"}),
    ]
    sec = f"{rng.choice(_SITES_V3)} Wing {rng.randint(1, 9)}"
    bid = f"{b[:3].upper()}-{rng.randint(10, 99)}"
    code = _weird_code(rng)
    msgs = [
        {"role": "user", "content": f"Find the {label} for the primary {b} in {sec}. Reply with only the code."},
        _tcall(t1, {"sector": sec}, f"p3_{tag}_0"),
        _tresp(t1, f"p3_{tag}_0", {"sector": sec, "primary_id": bid, "standby_id": f"{b[:3].upper()}-98"}),
        _tcall(t2, {f"{b}_id": bid}, f"p3_{tag}_1"),
        _tresp(t2, f"p3_{tag}_1", {f"{b}_id": bid, field: code}),
        _ans(code),
    ]
    return schemas, msgs


def build_gwc3_tasks() -> list[dict]:
    """64 long-session tool-use tasks for real on-policy quantized rollouts on zb-iq4xs + light-j75-v1s60-25.

    Every task prepends 1 or 2 unrelated completed tasks in context (mirroring combined transfer sessions)
    and tests both exact intermediate tool calls AND bare-code final replies (no `field: CODE`, no bolding,
    no redundant tool call after receiving the code).
    """
    tasks: list[dict] = []
    for i in range(64):
        rng = Random(f"gwc3-task-{i:02d}")
        d_idx = i % len(_DOMAINS_V3)
        dom, a, b, field = _DOMAINS_V3[d_idx]
        label = field.replace("_", " ")
        n_prior = 2 if (i % 4 != 0) else 1
        prior_schemas: list[dict] = []
        prior_msgs: list[dict] = []
        for p in range(n_prior):
            p_dom = _DOMAINS_V3[(d_idx + p + 1) % len(_DOMAINS_V3)]
            ps, pm = _make_prior_session_task(rng, p_dom, f"{i}_{p}")
            prior_schemas.extend(ps)
            prior_msgs.extend(pm)

        t1 = f"gwc3_{dom}_{a}_index"
        t2 = f"gwc3_{dom}_{b}_record"
        t3 = f"gwc3_{dom}_{b}_audit" if (i % 3 == 0) else None
        cur_schemas = [
            tool(t1, f"List {a} entries at a {dom} site.", site="Site name"),
            tool(t2, f"Look up details for one {b} reference.", **{f"{b}_ref": f"{b.title()} reference"}),
        ]
        if t3:
            cur_schemas.append(tool(t3, f"Fetch the final verified {label} for an audit key.", audit_key="Audit key"))

        # Deduplicate schemas by tool name
        seen_t = set()
        tools = []
        for sc in prior_schemas + cur_schemas:
            nm = sc["function"]["name"]
            if nm not in seen_t:
                seen_t.add(nm)
                tools.append(sc)

        site = f"{rng.choice(_SITES_V3)} Annex {rng.choice(('North', 'South', 'East', 'West'))}"
        good_ref = f"{b[:2].upper()}-{rng.randint(100, 999)}/{rng.choice(('A', 'B', 'C'))}"
        bad_ref = f"{b[:2].upper()}-{rng.randint(100, 999)}/{rng.choice(('X', 'Y', 'Z'))}"
        code = _weird_code(rng)

        # Build gold sequence of steps so rollout collector can evaluate BOTH final answer turn and mid tool turn
        user_q = (
            f"For {site}, find the active {b} with the lowest defect count and return only its {label}."
            if not t3
            else f"For {site}, find the active {b} with the lowest defect count, run its audit lookup, and return only its {label}."
        )
        prefix = [{"role": "system", "content": _SYSTEM}] + prior_msgs + [{"role": "user", "content": user_q}]
        out1 = {
            "site": site,
            "entries": [
                {f"{b}_ref": bad_ref, "status": "retired", "defects": 1},
                {f"{b}_ref": good_ref, "status": "active", "defects": 2},
                {f"{b}_ref": f"{b[:2].upper()}-999/Z", "status": "active", "defects": 7},
            ],
        }
        steps = [
            {"name": t1, "arguments": {"site": site}, "response": out1},
        ]
        if t3:
            akey = f"AUD:{rng.randint(1000, 9999)}-{rng.choice(('K', 'M', 'P'))}"
            steps.append(
                {
                    "name": t2,
                    "arguments": {f"{b}_ref": good_ref},
                    "response": {f"{b}_ref": good_ref, "audit_key": akey, "verified": True},
                }
            )
            steps.append(
                {
                    "name": t3,
                    "arguments": {"audit_key": akey},
                    "response": {"audit_key": akey, field: code, "done": True},
                }
            )
        else:
            steps.append(
                {
                    "name": t2,
                    "arguments": {f"{b}_ref": good_ref},
                    "response": {f"{b}_ref": good_ref, field: code, "status": "active"},
                }
            )

        tasks.append(
            {
                "task_id": f"gwc3_{dom}_{i:02d}",
                "field": field,
                "label": label,
                "tools": tools,
                "prefix": prefix,
                "steps": steps,
                "answer": code,
            }
        )
    return tasks
