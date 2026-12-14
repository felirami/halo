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


# 192 strictly disjoint short-answer factual prompts across 16 categories,
# heavily representing high-parenthetical, acronym/formula, sport-alias, genre/subgenre,
# religion/denomination, co-creator/screenwriter/producer, occupation, and bare-city queries.
# NOTE: Every gold and alias list contains ONLY bare single entities (no "City, Country", no "(...)").
_RAW_FACTS_R7: list[tuple[str, str, str, list[str]]] = [
    # --- 1. sport (20: heavy football/soccer, Formula One, hockey, rugby, table tennis, athletics) ---
    ("sport", "What sport does Lionel Messi play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Cristiano Ronaldo play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Pelé play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Diego Maradona play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Johan Cruyff play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Kylian Mbappé play?", "football", ["football", "association football", "soccer"]),
    ("sport", "What sport does Megan Rapinoe play?", "football", ["football", "association football", "soccer"]),
    (
        "sport",
        "What sport does Marta Vieira da Silva play?",
        "football",
        ["football", "association football", "soccer"],
    ),
    (
        "sport",
        "What sport does Ayrton Senna compete in?",
        "Formula One",
        ["Formula One", "Formula 1", "F1", "auto racing", "motorsport"],
    ),
    (
        "sport",
        "What sport does Lewis Hamilton compete in?",
        "Formula One",
        ["Formula One", "Formula 1", "F1", "auto racing", "motorsport"],
    ),
    (
        "sport",
        "What sport does Max Verstappen compete in?",
        "Formula One",
        ["Formula One", "Formula 1", "F1", "auto racing", "motorsport"],
    ),
    (
        "sport",
        "What sport does Michael Schumacher compete in?",
        "Formula One",
        ["Formula One", "Formula 1", "F1", "auto racing", "motorsport"],
    ),
    ("sport", "What sport does Wayne Gretzky play?", "ice hockey", ["ice hockey", "hockey"]),
    ("sport", "What sport does Serena Williams play?", "tennis", ["tennis"]),
    ("sport", "What sport does Michael Jordan play?", "basketball", ["basketball"]),
    ("sport", "What sport does Sachin Tendulkar play?", "cricket", ["cricket"]),
    ("sport", "What sport does Usain Bolt compete in?", "athletics", ["athletics", "track and field", "sprinting"]),
    ("sport", "What sport does Ma Long play?", "table tennis", ["table tennis", "ping pong"]),
    ("sport", "What sport does Jonah Lomu play?", "rugby union", ["rugby union", "rugby"]),
    ("sport", "What sport does Tom Brady play?", "American football", ["American football", "football"]),
    # --- 2. science_chem_bio (20: terms where models love adding formulas/acronyms in parentheses!) ---
    ("science", "What gas in the stratosphere absorbs most ultraviolet solar radiation?", "ozone", ["ozone", "O3"]),
    (
        "science",
        "What molecule carries genetic instructions in most living organisms?",
        "DNA",
        ["DNA", "deoxyribonucleic acid"],
    ),
    ("science", "What gas makes up about 78 percent of Earth's atmosphere?", "nitrogen", ["nitrogen", "N2"]),
    ("science", "What gas is released by plants during photosynthesis?", "oxygen", ["oxygen", "O2"]),
    ("science", "What simple sugar is the primary energy source for human cells?", "glucose", ["glucose"]),
    (
        "science",
        "What compound is common table salt chemically composed of?",
        "sodium chloride",
        ["sodium chloride", "NaCl"],
    ),
    (
        "science",
        "What toxic gas is produced by incomplete combustion of carbon fuels?",
        "carbon monoxide",
        ["carbon monoxide", "CO"],
    ),
    ("science", "What gas is the main component of natural gas?", "methane", ["methane", "CH4"]),
    (
        "science",
        "What nucleic acid serves as a messenger from DNA to ribosomes?",
        "RNA",
        ["RNA", "mRNA", "ribonucleic acid", "messenger RNA"],
    ),
    (
        "science",
        "What energy-carrying molecule powers most cellular reactions?",
        "ATP",
        ["ATP", "adenosine triphosphate"],
    ),
    (
        "science",
        "What medical imaging technique uses strong magnetic fields and radio waves?",
        "MRI",
        ["MRI", "magnetic resonance imaging"],
    ),
    ("science", "What scale measures the acidity or alkalinity of an aqueous solution?", "pH", ["pH", "pH scale"]),
    (
        "science",
        "What protein in red blood cells binds and transports oxygen?",
        "hemoglobin",
        ["hemoglobin", "haemoglobin"],
    ),
    (
        "science",
        "What organelle is known as the powerhouse of the cell?",
        "mitochondrion",
        ["mitochondrion", "mitochondria"],
    ),
    ("science", "What is the SI unit of frequency?", "hertz", ["hertz", "Hz"]),
    ("science", "What is the SI unit of pressure?", "pascal", ["pascal", "Pa"]),
    ("science", "What is the SI unit of electrical resistance?", "ohm", ["ohm"]),
    ("science", "What is the SI unit of force?", "newton", ["newton", "N"]),
    ("science", "What is the chemical symbol for silver?", "Ag", ["Ag"]),
    ("science", "What is the chemical symbol for potassium?", "K", ["K"]),
    # --- 3. genre_media (18: games, film, music genres prone to "(RTS)" / "X / Y" / subgenre tags) ---
    ("genre", "What video game genre is StarCraft?", "real-time strategy", ["real-time strategy", "RTS"]),
    (
        "genre",
        "What video game genre is Civilization?",
        "turn-based strategy",
        ["turn-based strategy", "4X", "strategy"],
    ),
    ("genre", "What video game genre is Doom?", "first-person shooter", ["first-person shooter", "FPS"]),
    ("genre", "What video game genre is Final Fantasy?", "role-playing game", ["role-playing game", "RPG", "JRPG"]),
    ("genre", "What video game genre is Tetris?", "puzzle", ["puzzle", "puzzle game"]),
    ("genre", "What video game genre is Super Mario Bros.?", "platformer", ["platformer", "platform game"]),
    ("genre", "What television genre is Seinfeld?", "sitcom", ["sitcom", "situation comedy", "comedy"]),
    ("genre", "What television genre is The Office?", "mockumentary", ["mockumentary", "sitcom", "comedy"]),
    ("genre", "What genre is Kind of Blue by Miles Davis?", "jazz", ["jazz", "modal jazz"]),
    ("genre", "What genre is Neuromancer by William Gibson?", "cyberpunk", ["cyberpunk", "science fiction"]),
    ("genre", "What genre is Blade Runner?", "science fiction", ["science fiction", "sci-fi", "neo-noir"]),
    ("genre", "What genre is The Shining?", "horror", ["horror", "psychological horror"]),
    ("genre", "What genre is The Lord of the Rings?", "fantasy", ["fantasy", "high fantasy"]),
    ("genre", "What genre is Illmatic by Nas?", "hip hop", ["hip hop", "hip-hop", "rap"]),
    ("genre", "What genre is Macbeth?", "tragedy", ["tragedy", "drama"]),
    ("genre", "What genre is The Importance of Being Earnest?", "comedy", ["comedy", "satire"]),
    ("genre", "What music genre is associated with BTS?", "K-pop", ["K-pop", "pop"]),
    ("genre", "What music genre is Bob Marley most famous for?", "reggae", ["reggae"]),
    # --- 4. religion (12: prone to "Christianity (specifically...)" or "Islam (Sunni)") ---
    ("religion", "What religion is associated with the Quran?", "Islam", ["Islam"]),
    ("religion", "What religion is associated with the Torah?", "Judaism", ["Judaism"]),
    ("religion", "What religion is associated with the Bhagavad Gita?", "Hinduism", ["Hinduism"]),
    ("religion", "What religion was founded by Siddhartha Gautama?", "Buddhism", ["Buddhism"]),
    ("religion", "What religion is associated with the Adi Granth?", "Sikhism", ["Sikhism"]),
    ("religion", "What religion is associated with the Talmud?", "Judaism", ["Judaism"]),
    ("religion", "What ancient Iranian religion was founded by Zoroaster?", "Zoroastrianism", ["Zoroastrianism"]),
    (
        "religion",
        "What traditional religion centers on kami spirits and torii gates?",
        "Shinto",
        ["Shinto", "Shintoism"],
    ),
    ("religion", "What religion is associated with the Tripitaka?", "Buddhism", ["Buddhism"]),
    ("religion", "What religion is associated with the New Testament?", "Christianity", ["Christianity"]),
    ("religion", "What Indian religion emphasizes ahimsa and was taught by Mahavira?", "Jainism", ["Jainism"]),
    (
        "religion",
        "What Chinese philosophical and religious tradition is attributed to Laozi?",
        "Taoism",
        ["Taoism", "Daoism"],
    ),
    # --- 5. occupation (18: prone to full bio sentences or "X, Y, and Z") ---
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
    ("occupation", "What is Frida Kahlo's occupation?", "painter", ["painter", "artist"]),
    ("occupation", "What is Niels Bohr's occupation?", "physicist", ["physicist"]),
    # --- 6. producer_screenwriter_creator (14: prone to "(with co-production by...)" / "(co-written by...)") ---
    (
        "creator",
        "Who was the primary producer of The Beatles' albums at Abbey Road?",
        "George Martin",
        ["George Martin"],
    ),
    ("creator", "Who produced Michael Jackson's album Thriller?", "Quincy Jones", ["Quincy Jones"]),
    ("creator", "Who wrote the screenplay for Pulp Fiction?", "Quentin Tarantino", ["Quentin Tarantino", "Tarantino"]),
    ("creator", "Who wrote the screenplay for Chinatown?", "Robert Towne", ["Robert Towne", "Towne"]),
    (
        "creator",
        "Who wrote the screenplay for Eternal Sunshine of the Spotless Mind?",
        "Charlie Kaufman",
        ["Charlie Kaufman", "Kaufman"],
    ),
    ("creator", "Who wrote the screenplay for The Social Network?", "Aaron Sorkin", ["Aaron Sorkin", "Sorkin"]),
    ("creator", "Who created the manga One Piece?", "Eiichiro Oda", ["Eiichiro Oda", "Oda"]),
    ("creator", "Who created the manga Dragon Ball?", "Akira Toriyama", ["Akira Toriyama", "Toriyama"]),
    ("creator", "Who created the television series Breaking Bad?", "Vince Gilligan", ["Vince Gilligan", "Gilligan"]),
    ("creator", "Who created the television series The Wire?", "David Simon", ["David Simon", "Simon"]),
    ("creator", "Who created the Python programming language?", "Guido van Rossum", ["Guido van Rossum"]),
    ("creator", "Who created the Linux kernel?", "Linus Torvalds", ["Linus Torvalds", "Torvalds"]),
    ("creator", "Who invented the World Wide Web?", "Tim Berners-Lee", ["Tim Berners-Lee"]),
    ("creator", "Who composed the score for Star Wars?", "John Williams", ["John Williams", "Williams"]),
    # --- 7. place_of_birth (14: strictly BARE CITY ONLY — NO "City, Country"!) ---
    ("place_of_birth", "What city was Pablo Picasso born in?", "Malaga", ["Malaga", "Málaga"]),
    ("place_of_birth", "What city was Albert Einstein born in?", "Ulm", ["Ulm"]),
    ("place_of_birth", "What village was Nikola Tesla born in?", "Smiljan", ["Smiljan"]),
    ("place_of_birth", "What city was Ludwig van Beethoven born in?", "Bonn", ["Bonn"]),
    ("place_of_birth", "What city was Galileo Galilei born in?", "Pisa", ["Pisa"]),
    ("place_of_birth", "What town was Charles Darwin born in?", "Shrewsbury", ["Shrewsbury"]),
    ("place_of_birth", "What town was William Shakespeare born in?", "Stratford-upon-Avon", ["Stratford-upon-Avon"]),
    ("place_of_birth", "What city was Wolfgang Amadeus Mozart born in?", "Salzburg", ["Salzburg"]),
    ("place_of_birth", "What city was Napoleon Bonaparte born in?", "Ajaccio", ["Ajaccio"]),
    ("place_of_birth", "What town was Leonardo da Vinci born in?", "Vinci", ["Vinci"]),
    ("place_of_birth", "What city was Marie Curie born in?", "Warsaw", ["Warsaw"]),
    ("place_of_birth", "What city was Johannes Gutenberg born in?", "Mainz", ["Mainz"]),
    ("place_of_birth", "What city was Fyodor Dostoevsky born in?", "Moscow", ["Moscow"]),
    ("place_of_birth", "What city was Hans Christian Andersen born in?", "Odense", ["Odense"]),
    # --- 8. author (14) ---
    ("author", "Who is the author of Crime and Punishment?", "Fyodor Dostoevsky", ["Fyodor Dostoevsky", "Dostoevsky"]),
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
    ("author", "Who is the author of Beloved?", "Toni Morrison", ["Toni Morrison", "Morrison"]),
    ("author", "Who is the author of Middlemarch?", "George Eliot", ["George Eliot", "Mary Ann Evans"]),
    ("author", "Who is the author of The Metamorphosis?", "Franz Kafka", ["Franz Kafka", "Kafka"]),
    ("author", "Who is the author of Things Fall Apart?", "Chinua Achebe", ["Chinua Achebe", "Achebe"]),
    ("author", "Who is the author of The Name of the Rose?", "Umberto Eco", ["Umberto Eco", "Eco"]),
    ("author", "Who is the author of The Handmaid's Tale?", "Margaret Atwood", ["Margaret Atwood", "Atwood"]),
    # --- 9. director (12) ---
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
    ("director", "Who was the director of In the Mood for Love?", "Wong Kar-wai", ["Wong Kar-wai", "Wong Kar Wai"]),
    ("director", "Who was the director of Pan's Labyrinth?", "Guillermo del Toro", ["Guillermo del Toro", "del Toro"]),
    # --- 10. composer (10) ---
    ("composer", "Who was the composer of The Four Seasons?", "Antonio Vivaldi", ["Antonio Vivaldi", "Vivaldi"]),
    (
        "composer",
        "Who was the composer of Swan Lake?",
        "Pyotr Ilyich Tchaikovsky",
        ["Pyotr Ilyich Tchaikovsky", "Tchaikovsky"],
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
    ("composer", "Who was the composer of Carmen?", "Georges Bizet", ["Georges Bizet", "Bizet"]),
    ("composer", "Who was the composer of The Planets?", "Gustav Holst", ["Gustav Holst", "Holst"]),
    ("composer", "Who was the composer of Rhapsody in Blue?", "George Gershwin", ["George Gershwin", "Gershwin"]),
    ("composer", "Who was the composer of Tosca?", "Giacomo Puccini", ["Giacomo Puccini", "Puccini"]),
    # --- 11. capital (10) ---
    ("capital", "What is the capital of Norway?", "Oslo", ["Oslo"]),
    ("capital", "What is the capital of Peru?", "Lima", ["Lima"]),
    ("capital", "What is the capital of Kenya?", "Nairobi", ["Nairobi"]),
    ("capital", "What is the capital of Iceland?", "Reykjavik", ["Reykjavik", "Reykjavík"]),
    ("capital", "What is the capital of Thailand?", "Bangkok", ["Bangkok"]),
    ("capital", "What is the capital of Vietnam?", "Hanoi", ["Hanoi"]),
    ("capital", "What is the capital of Hungary?", "Budapest", ["Budapest"]),
    ("capital", "What is the capital of Chile?", "Santiago", ["Santiago"]),
    ("capital", "What is the capital of Romania?", "Bucharest", ["Bucharest"]),
    ("capital", "What is the capital of Ethiopia?", "Addis Ababa", ["Addis Ababa"]),
    # --- 12. country (10) ---
    ("country", "What country is the city of Kyoto in?", "Japan", ["Japan"]),
    ("country", "What country is the city of Krakow in?", "Poland", ["Poland"]),
    ("country", "What country is the city of Gothenburg in?", "Sweden", ["Sweden"]),
    ("country", "What country is the city of Antwerp in?", "Belgium", ["Belgium"]),
    ("country", "What country is the city of Thessaloniki in?", "Greece", ["Greece"]),
    ("country", "What country is the city of Chiang Mai in?", "Thailand", ["Thailand"]),
    ("country", "What country is the city of Dubrovnik in?", "Croatia", ["Croatia"]),
    ("country", "What country is the city of Guadalajara in?", "Mexico", ["Mexico"]),
    ("country", "What country is the city of Bergen in?", "Norway", ["Norway"]),
    ("country", "What country is the city of Busan in?", "South Korea", ["South Korea", "Republic of Korea"]),
    # --- 13. history & geography (20) ---
    ("history", "In what year did the French Revolution begin?", "1789", ["1789"]),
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
    ("history", "In what year did the RMS Titanic sink?", "1912", ["1912"]),
    ("history", "Who developed the smallpox vaccine in 1796?", "Edward Jenner", ["Edward Jenner", "Jenner"]),
    ("history", "Who was the ancient Greek philosopher who taught Alexander the Great?", "Aristotle", ["Aristotle"]),
    (
        "history",
        "Which explorer led the first expedition to circumnavigate the Earth starting in 1519?",
        "Ferdinand Magellan",
        ["Ferdinand Magellan", "Magellan"],
    ),
    (
        "history",
        "Which empire built the Hagia Sophia in the sixth century?",
        "Byzantine Empire",
        ["Byzantine Empire", "Eastern Roman Empire"],
    ),
    (
        "history",
        "What treaty ended the Thirty Years' War in 1648?",
        "Peace of Westphalia",
        ["Peace of Westphalia", "Treaty of Westphalia"],
    ),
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
        "What is the largest freshwater lake by surface area in the world?",
        "Lake Superior",
        ["Lake Superior", "Superior"],
    ),
]


def build_fact_prompts_r7() -> list[dict]:
    assert len(_RAW_FACTS_R7) == 192, len(_RAW_FACTS_R7)
    items = []
    for idx, (cat, q, gold, aliases) in enumerate(_RAW_FACTS_R7, 1):
        items.append(
            {
                "task_id": f"fact4_{cat}_{idx:03d}",
                "category": cat,
                "question": q,
                "prompt_text": f"{q}\n\nReply with just the short answer.",
                "gold": gold,
                "aliases": aliases,
            }
        )
    return items


# --- Part B: 64 brand-new `gwc4_*` tool tasks (32 1-step direct messy-copy + 32 2-3-step long-session messy-copy) ---
_SYSTEM = "Use the read-only tools one at a time. Finish with just the requested code."

_DOMAINS_V4 = (
    ("lantern", "fixture", "lens", "serial_code"),
    ("tapestry", "loom", "swatch", "archive_tag"),
    ("pottery", "glaze", "vessel", "kiln_code"),
    ("clockwork", "gear", "caliber", "bench_code"),
    ("orchard", "graft", "scion", "plot_token"),
    ("compass", "dial", "needle", "bearing_id"),
    ("violin", "bridge", "varnish", "luthier_code"),
    ("lighthouse", "prism", "shutter", "watch_code"),
)

_MOTIFS_V4 = (
    "amber ridge",
    "cedar mist",
    "copper fern",
    "cobalt tide",
    "silver birch",
    "ochre dune",
    "mossy arch",
    "indigo bay",
    "quartz hollow",
    "slate harbor",
    "saffron meadow",
    "pewter cove",
    "vermilion pier",
    "jade terrace",
    "russet glen",
    "ivory beacon",
)

_ZONES_V4 = ("north-04", "south-19", "west-08", "east-12", "central-03", "harbor-21")


def _weird_code(rng: Random) -> str:
    p1 = "".join(rng.choice("0123456789ABCDEF") for _ in range(3))
    p2 = "".join(rng.choice("0123456789ABCDEF") for _ in range(6))
    return f"{p1}-{p2}"


def _messy_param(rng: Random, motif: str, num: int) -> str:
    style = rng.randint(0, 4)
    if style == 0:
        return f"{motif} no. {num:04d} / {rng.choice(('x', 'a', 'k'))}"
    if style == 1:
        return f"{motif.title()} [{num}.{rng.randint(1, 9):02d}]"
    if style == 2:
        return f"{motif} (v{rng.randint(1, 3)}.{num:03d})"
    if style == 3:
        return f"{motif} / {num:04d}-{rng.randint(1, 3)}{rng.choice(('a', 'b'))}"
    return f"{motif.title()} (set {num:04d})"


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


def _make_prior_turn(rng: Random, dom_tuple: tuple[str, str, str, str], tag: str) -> tuple[list[dict], list[dict]]:
    dom, a, b, field = dom_tuple
    t_card = f"gwc4_{dom}_{b}_card"
    label = field.replace("_", " ")
    schemas = [
        tool(
            t_card,
            f"Read one {dom} {b} card by exact {a} and {b} keys.",
            **{a: f"Exact {a} identifier", b: f"Exact {b} label"},
        ),
    ]
    num = rng.randint(100, 999)
    a_val = f"{num:04d} / {rng.choice(_ZONES_V4)}"
    b_val = _messy_param(rng, rng.choice(_MOTIFS_V4), num)
    code = _weird_code(rng)
    msgs = [
        {
            "role": "user",
            "content": f"Look up the {dom} {b} card for {a} `{a_val}` and {b} `{b_val}` and return only its {label}.",
        },
        _tcall(t_card, {a: a_val, b: b_val}, f"p4_{tag}_0"),
        _tresp(t_card, f"p4_{tag}_0", {a: a_val, b: b_val, field: code}),
        _ans(code),
    ]
    return schemas, msgs


def build_gwc4_tasks() -> list[dict]:
    """64 strictly disjoint messy-copy + 1-step-stop-discipline tasks in `gwc4_*` namespace:
    - Tasks 0..31 (32 tasks): 1-STEP direct messy-copy card lookups (half cold, half with 1 prior turn).
      Directly mirrors the exact structural failure class of `copy-dev-wallpaper-02-0` (copying exact messy
      arguments on step 0, then IMMEDIATELY stopping and outputting the bare code on step 1 without repeating
      the card lookup!).
    - Tasks 32..63 (32 tasks): 2-STEP messy-copy index -> card lookups (with 1-2 prior turns in context),
      requiring exact copy of messy strings from index output + clean stop with bare code.
    """
    tasks: list[dict] = []
    for i in range(64):
        rng = Random(f"gwc4-task-{i:02d}")
        d_idx = i % len(_DOMAINS_V4)
        dom, a, b, field = _DOMAINS_V4[d_idx]
        label = field.replace("_", " ")
        is_one_step = i < 32

        t_index = f"gwc4_{dom}_index"
        t_card = f"gwc4_{dom}_{b}_card"
        cur_schemas = [
            tool(
                t_index,
                f"Open one {dom} catalog index page.",
                catalog="Exact catalog title",
                page="Exact page reference",
            ),
            tool(
                t_card,
                f"Read one {dom} {b} card by exact {a} and {b} keys.",
                **{a: f"Exact {a} identifier", b: f"Exact {b} label"},
            ),
        ]

        prior_schemas: list[dict] = []
        prior_msgs: list[dict] = []
        n_prior = (1 if i % 2 == 1 else 0) if is_one_step else (2 if i % 3 != 0 else 1)
        for p in range(n_prior):
            p_dom = _DOMAINS_V4[(d_idx + p + 1) % len(_DOMAINS_V4)]
            ps, pm = _make_prior_turn(rng, p_dom, f"{i}_{p}")
            prior_schemas.extend(ps)
            prior_msgs.extend(pm)

        seen_t = set()
        tools = []
        for sc in prior_schemas + cur_schemas:
            nm = sc["function"]["name"]
            if nm not in seen_t:
                seen_t.add(nm)
                tools.append(sc)

        num = rng.randint(100, 999)
        zone = rng.choice(_ZONES_V4)
        a_val = f"{num:04d} / {zone}"
        motif = rng.choice(_MOTIFS_V4)
        b_val = _messy_param(rng, motif, num)
        code = _weird_code(rng)

        if is_one_step:
            user_q = f"Look up the {dom} {b} card for {a} `{a_val}` and {b} `{b_val}`. Reply with only the {label}."
            steps = [
                {
                    "name": t_card,
                    "arguments": {a: a_val, b: b_val},
                    "response": {a: a_val, b: b_val, field: code, "verified": True},
                }
            ]
        else:
            cat_title = f"{motif} extras / {num:04d}" if i % 2 == 0 else f"{motif.title()} (set {num:04d})"
            page_ref = f"p. {num:04d}-{rng.choice(('A', 'C', 'D', 'G'))}"
            decoy_b = _messy_param(rng, rng.choice(_MOTIFS_V4), num)
            user_q = (
                f"Check {dom} catalog `{cat_title}` on `{page_ref}` to find the active {b} entry, "
                f"read its {b} card using the exact strings shown, and reply with only its {label}."
            )
            steps = [
                {
                    "name": t_index,
                    "arguments": {"catalog": cat_title, "page": page_ref},
                    "response": {
                        "catalog": cat_title,
                        "page": page_ref,
                        "entries": [
                            {a: f"{num:04d} / archive-99", b: decoy_b, "status": "retired"},
                            {a: a_val, b: b_val, "status": "active"},
                        ],
                    },
                },
                {
                    "name": t_card,
                    "arguments": {a: a_val, b: b_val},
                    "response": {a: a_val, b: b_val, field: code, "status": "active"},
                },
            ]

        prefix = [{"role": "system", "content": _SYSTEM}] + prior_msgs + [{"role": "user", "content": user_q}]
        tasks.append(
            {
                "task_id": f"gwc4_{'1step' if is_one_step else '2step'}_{dom}_{i:02d}",
                "kind": "1step_copy_stop" if is_one_step else "2step_copy_stop",
                "field": field,
                "label": label,
                "tools": tools,
                "prefix": prefix,
                "steps": steps,
                "answer": code,
            }
        )
    return tasks
