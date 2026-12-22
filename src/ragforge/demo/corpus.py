"""A deterministic corpus of any size, with labelled questions and repeatable revisions.

Every document describes one fictional service: a few facts that only it states, and
paragraphs many documents share. A seed and a size give the same bytes on every platform,
because every choice is a hash and not a random generator whose algorithm could change.
`manifest.json` lists each file with its SHA-256, so a corpus is versioned by its manifest
and never has to be committed.

`revise` changes a share of the documents the way real edits do: one section changes, the
rest stays. Facts never change, so the questions stay valid for every revision.
"""

import hashlib
import html
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import orjson
from pydantic import BaseModel, Field

GENERATOR = "demo-corpus@1"
MANIFEST = "manifest.json"
QUESTIONS = "questions.jsonl"
DOCUMENTS = "documents"
MAX_QUESTIONS = 64
DOCUMENTS_PER_DIRECTORY = 1000


def _words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


ADJECTIVES = _words(
    "Amber Ancient Autumn Azure Bright Bronze Calm Cedar Clear Cobalt Coral Crimson Crystal "
    "Distant Eager Early Ember Fallow Gentle Golden Granite Hidden Hollow Indigo Ivory Jade "
    "Linen Lunar Marble Mellow Misty Narrow Northern Olive Opal Pale Polar Quiet Rapid Russet "
    "Sable Silver Solar Steady Sunlit Umber Velvet Violet"
)
NOUNS = _words(
    "Anchor Archive Beacon Bridge Canal Cascade Compass Courier Dispatch Exchange Ferry Forge "
    "Gateway Harbor Harvest Junction Lantern Ledger Lighthouse Loom Mill Orchard Outpost Pier "
    "Quarry Registry Relay Reservoir Scheduler Signal Terminal Weaver"
)
TEAMS = _words(
    "Atlas Borealis Cypress Dorado Equinox Fjord Glacier Horizon Isthmus Juniper Kestrel "
    "Lagoon Meridian Nimbus Osprey Pinnacle"
)
REGIONS = _words(
    "Frankfurt Dublin Stockholm Milan Zurich Warsaw Madrid Osaka Singapore Mumbai Sydney "
    "Toronto Oregon Ohio Virginia Santiago"
)
PURPOSES = (
    "routes parcel updates to the customer notification system",
    "collects meter readings and turns them into hourly totals",
    "matches invoices with bank statements for the finance department",
    "prepares search suggestions for the online catalogue",
    "converts scanned forms into structured case files",
    "distributes price changes to the shops of every country",
    "records door events for the building security office",
    "schedules maintenance visits for wind turbines",
    "publishes timetable changes to the station displays",
    "checks medical orders against the stock of the pharmacy",
    "archives call transcripts for the quality department",
    "translates product descriptions for the partner portal",
)


class _Fact(NamedTuple):
    section: str
    sentence: str
    question: str


FACTS = (
    _Fact(
        "Delivery",
        "{name} retries a failed delivery {retries} times before it parks the message.",
        "How many retries does {name} attempt for failing deliveries?",
    ),
    _Fact(
        "Delivery",
        "A request to {name} times out after {timeout} milliseconds.",
        "When do requests to the {name} time out?",
    ),
    _Fact(
        "Storage",
        "{name} retains processed records for {retention} days and then deletes them.",
        "How long does the {name} keep records after processing?",
    ),
    _Fact(
        "Operation",
        "The {team} team owns {name} and answers its pages.",
        "Which team is responsible for answering pages about {name}?",
    ),
    _Fact(
        "Storage",
        "{name} replicates every write from {region} to {other_region}.",
        "Where are the writes of {name} replicated?",
    ),
    _Fact(
        "Storage",
        "{name} compacts its partitions every night at {hour:02d}:{minute:02d} UTC.",
        "At what time are partitions compacted by {name}?",
    ),
    _Fact(
        "Delivery",
        "One instance of {name} handles {capacity} events per second.",
        "How many events can a single {name} instance handle each second?",
    ),
    _Fact(
        "Delivery",
        "{name} rejects any payload larger than {payload} megabytes.",
        "What is the largest payload that {name} accepts?",
    ),
)
SECTIONS = ("Delivery", "Storage", "Operation")
PARAGRAPHS = {
    "Delivery": (
        "Messages arrive in batches. The service acknowledges a batch only after every message "
        "in it was stored, so a restart repeats work but never loses it. Consumers must "
        "therefore tolerate duplicates, and most of them compare identifiers to do so.",
        "Callers send an idempotency key with each request. A repeated key returns the first "
        "answer without running the operation again. Keys are remembered for one day, which is "
        "longer than any client keeps retrying.",
        "Backpressure is signalled with status 429 and a header that says when to come back. "
        "Clients that ignore the header are slowed down one by one, so a single noisy client "
        "cannot delay the others.",
        "The queue in front of the service absorbs short peaks. When it grows for longer than a "
        "few minutes, a second group of instances starts on its own and stops again after the "
        "queue has been empty for a while.",
        "Every response carries the version of the schema it was written with. Old versions are "
        "supported until no caller has asked for them for a full quarter, and the removal is "
        "announced twice.",
    ),
    "Storage": (
        "State lives in a relational database with one writer and two readers. Reports use the "
        "readers, so an expensive query cannot slow down the write path. The delay between "
        "writer and readers is measured and shown on the dashboard.",
        "Large attachments are stored as objects and referenced by their digest. Two records "
        "with the same attachment share one object, and an object is deleted only when no "
        "record refers to it any more.",
        "Backups are taken every six hours and restored into an empty environment once a week. "
        "A backup that was never restored is not counted as a backup, and the weekly report "
        "says how long the restore took.",
        "Indexes are derived data. They can be rebuilt from the primary store at any time, and "
        "a rebuild runs next to the live index until both give the same answers.",
        "Personal data is encrypted with a key per customer. Deleting the key makes the data "
        "unreadable in every copy, including the backups, without touching them.",
    ),
    "Operation": (
        "A release goes to one instance first and stays there for an hour. If the error rate "
        "does not move, the remaining instances follow in two steps. A rollback uses the same "
        "path and needs no approval.",
        "The runbook starts with the three questions that solved most incidents: what changed, "
        "who is affected, and can the change be undone. Everything else is a reference for the "
        "rarer cases.",
        "Dashboards show the time a request waits, the time it is processed, and the share of "
        "requests that fail. Alerts look at symptoms that customers notice, not at the usage "
        "of a single machine.",
        "Load tests repeat the traffic of the busiest hour of the last month at twice its "
        "speed. Their results are kept with the release, so a slow decline becomes visible "
        "before customers report it.",
        "Configuration is reviewed like code. A change that turns off a safety check needs a "
        "second reviewer and an end date, after which the check turns itself on again.",
    ),
}
FORMATS = (".md", ".md", ".md", ".md", ".md", ".md", ".md", ".html", ".html", ".txt")


class CorpusFile(BaseModel):
    sha256: str
    size_bytes: int
    revisions: list[int] = Field(default_factory=list, description="Revisions that changed it")


class CorpusManifest(BaseModel):
    """What was generated. `corpus_sha256` identifies the documents' content as a whole."""

    generator: str = GENERATOR
    seed: int
    documents: int
    revision: int = 0
    questions: int
    questions_sha256: str
    corpus_sha256: str
    size_bytes: int
    files: dict[str, CorpusFile]


def _number(*key: object) -> int:
    data = "\x1f".join(str(part) for part in key).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8, person=b"ragforge-demo").digest())


def _pick[T](options: Sequence[T], *key: object) -> T:
    return options[_number(*key) % len(options)]


class _Service:
    """Everything one document says, derived from the seed and its position."""

    def __init__(self, seed: int, index: int, name: str) -> None:
        self.name = name
        key = (seed, index)
        region = _number(*key, "region") % len(REGIONS)
        distance = 1 + _number(*key, "other_region") % (len(REGIONS) - 1)
        self.values = {
            "name": name,
            "retries": 2 + _number(*key, "retries") % 9,
            "timeout": 150 + 50 * (_number(*key, "timeout") % 90),
            "retention": 7 + _number(*key, "retention") % 90,
            "capacity": 100 * (1 + _number(*key, "capacity") % 90),
            "payload": 2 + _number(*key, "payload") % 60,
            "team": _pick(TEAMS, *key, "team"),
            "region": REGIONS[region],
            "other_region": REGIONS[(region + distance) % len(REGIONS)],
            "hour": _number(*key, "hour") % 24,
            "minute": 5 * (_number(*key, "minute") % 12),
        }
        self.purpose = _pick(PURPOSES, *key, "purpose")
        self.suffix = _pick(FORMATS, *key, "format")
        self.paragraphs = {
            section: sorted(PARAGRAPHS[section], key=lambda p: _number(*key, section, p))[:2]
            for section in SECTIONS
        }
        directory = f"{index // DOCUMENTS_PER_DIRECTORY:04d}"
        self.path = f"{DOCUMENTS}/{directory}/{name.lower().replace(' ', '-')}{self.suffix}"

    def fact(self, fact: _Fact) -> str:
        return fact.sentence.format(**self.values)

    def sections(self, seed: int, revisions: Sequence[int]) -> list[tuple[str, list[str]]]:
        content = [
            (
                "Overview",
                [
                    f"{self.name} {self.purpose}. It was built because the previous process "
                    "depended on files that people copied by hand."
                ],
            )
        ]
        for section in SECTIONS:
            facts = " ".join(self.fact(fact) for fact in FACTS if fact.section == section)
            first, second = self.paragraphs[section]
            content.append((section, [first, facts, second]))
        log = [f"Revision 0: the first description of {self.name} was published."]
        for revision in revisions:
            team = _pick(TEAMS, seed, self.name, revision, "reviewer")
            log.append(
                f"Revision {revision}: the {team} team reviewed this page and corrected the "
                "links to the dashboards."
            )
        content.append(("Change log", log))
        return content

    def render(self, seed: int, revisions: Sequence[int]) -> bytes:
        sections = self.sections(seed, revisions)
        if self.suffix == ".html":
            body = "\n".join(
                f"<h2>{title}</h2>\n" + "\n".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
                for title, paragraphs in sections
            )
            return (
                f"<!doctype html>\n<html><head><title>{self.name}</title></head>\n"
                f"<body>\n<h1>{self.name}</h1>\n{body}\n</body></html>\n"
            ).encode()
        mark = ("# ", "## ") if self.suffix == ".md" else ("", "")
        parts = [mark[0] + self.name]
        for title, paragraphs in sections:
            parts += [mark[1] + title, *paragraphs]
        return ("\n\n".join(parts) + "\n").encode()


def _services(seed: int, count: int) -> list[_Service]:
    names = sorted(
        (f"{adjective} {noun}" for adjective in ADJECTIVES for noun in NOUNS),
        key=lambda name: _number(seed, name),
    )
    services = []
    for index in range(count):
        cycle, position = divmod(index, len(names))
        name = names[position] + (f" {cycle + 1}" if cycle else "")
        services.append(_Service(seed, index, name))
    return services


def _questions(services: Sequence[_Service]) -> bytes:
    """One question for each of up to MAX_QUESTIONS documents, spread over the corpus."""

    count = min(MAX_QUESTIONS, len(services))
    lines = []
    for number in range(count):
        service = services[number * len(services) // count]
        fact = FACTS[number % len(FACTS)]
        lines.append(
            orjson.dumps(
                {
                    "id": f"q{number + 1:02d}",
                    "question": fact.question.format(**service.values),
                    "documents": [service.path],
                    "evidence": [service.fact(fact)],
                }
            )
        )
    return b"\n".join(lines) + b"\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _summarized(manifest: CorpusManifest) -> CorpusManifest:
    listing = "".join(f"{path} {file.sha256}\n" for path, file in sorted(manifest.files.items()))
    manifest.corpus_sha256 = _sha256(listing.encode())
    manifest.size_bytes = sum(file.size_bytes for file in manifest.files.values())
    return manifest


def _save(root: Path, manifest: CorpusManifest) -> None:
    data = orjson.dumps(manifest.model_dump(), option=orjson.OPT_INDENT_2)
    (root / MANIFEST).write_bytes(data + b"\n")


def _write(root: Path, service: _Service, seed: int, revisions: list[int]) -> CorpusFile:
    data = service.render(seed, revisions)
    path = root / service.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return CorpusFile(sha256=_sha256(data), size_bytes=len(data), revisions=revisions)


def generate(root: Path, documents: int, seed: int = 7) -> CorpusManifest:
    """Write a new corpus into `root`, which must be empty or not exist yet."""

    if documents < 1:
        raise ValueError("a corpus needs at least one document")
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"{root} is not empty")
    root.mkdir(parents=True, exist_ok=True)
    services = _services(seed, documents)
    questions = _questions(services)
    (root / QUESTIONS).write_bytes(questions)
    manifest = _summarized(
        CorpusManifest(
            seed=seed,
            documents=documents,
            questions=questions.count(b"\n"),
            questions_sha256=_sha256(questions),
            corpus_sha256="",
            size_bytes=0,
            files={service.path: _write(root, service, seed, []) for service in services},
        )
    )
    _save(root, manifest)
    return manifest


def load_manifest(root: Path) -> CorpusManifest:
    try:
        manifest = CorpusManifest.model_validate_json((root / MANIFEST).read_bytes())
    except (OSError, ValueError) as error:
        raise ValueError(f"{root} holds no demo corpus") from error
    if manifest.generator != GENERATOR:
        raise ValueError(f"{root} was made by {manifest.generator}, not {GENERATOR}")
    return manifest


def revise(root: Path, share: float) -> list[Path]:
    """Change `share` of the documents (at least one) and return their paths.

    Which ones is decided by the seed and the revision number, so repeating the same
    revisions on the same corpus gives the same bytes.
    """

    if not 0 < share <= 1:
        raise ValueError("share must be above 0 and at most 1")
    manifest = load_manifest(root)
    revision = manifest.revision + 1
    services = _services(manifest.seed, manifest.documents)
    count = max(1, round(share * len(services)))
    chosen = sorted(services, key=lambda s: _number(manifest.seed, "revise", revision, s.path))
    for service in chosen[:count]:
        revisions = [*manifest.files[service.path].revisions, revision]
        manifest.files[service.path] = _write(root, service, manifest.seed, revisions)
    manifest.revision = revision
    _save(root, _summarized(manifest))
    return sorted(root / service.path for service in chosen[:count])


def verify(root: Path) -> list[str]:
    """Files that are missing or differ from the manifest; empty when the corpus is intact."""

    manifest = load_manifest(root)
    expected = {path: file.sha256 for path, file in manifest.files.items()}
    expected[QUESTIONS] = manifest.questions_sha256
    return [
        path
        for path, sha256 in sorted(expected.items())
        if not (root / path).is_file() or _sha256((root / path).read_bytes()) != sha256
    ]


def document_paths(root: Path) -> list[Path]:
    return [root / path for path in sorted(load_manifest(root).files)]
