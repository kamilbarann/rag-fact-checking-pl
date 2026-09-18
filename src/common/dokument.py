"""The corpus document contract shared by every source (docs/format_dokumentu.md).

One record describes one frozen version of one source document. Extractors for
gov.pl, GUS and Wikipedia all emit this shape and all validate through
`validate` here, so the contract has one implementation rather than three
drifting ones.

Two rules in the contract are load-bearing and are enforced, not merely
documented:

* `published_at` is mandatory and must be a real calendar date. A missing date
  does not silently become the fetch date, the dump date or the first of
  January; it holds the document out of the indexed corpus and lands in the
  problem register instead.
* `domains` describes the composition of the corpus for tables 3.4 and 3.5.
  It must never reach retrieval. The claim's domain is a label the researcher
  assigns during qualification, and a working system answering a user would not
  have it, so filtering on it would leak qualification into the metrics.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

SCHEMA_VERSION = 1

DOMAINS = frozenset({
    "zdrowie_publiczne",
    "bezpieczenstwo_panstwa",
    "procesy_wyborcze",
    "nadzor_finansowy",
    "instytucje_europejskie",
    "ratownictwo_kryzysowe",
    "ekologia_regulacyjna",
})

SOURCES = frozenset({"mz", "gis", "mswia", "pkw", "knf", "rcb", "gus", "wikipedia"})

SOURCE_TYPES = frozenset({"html", "pdf", "wikitext"})

# What kind of date `published_at` actually is. An update date is not an
# invented date, and for the purpose the date serves in a fragment header --
# telling the reader how old the evidence is -- it is informative. What must
# never happen is passing one off as the other, so the record says which it is
# and the header repeats it.
DATE_KINDS = frozenset({"publikacja", "aktualizacja"})

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """A record does not satisfy docs/format_dokumentu.md."""


def normalise_text(text: str) -> str:
    """Unicode NFC, LF line endings, no leading or trailing whitespace.

    Normalisation happens before the checksum is taken, so the same document
    extracted twice on two machines yields the same content_hash.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def content_hash(text: str) -> str:
    """SHA-256 of exactly the bytes stored in `text`, not of the source file."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_id(source: str, source_key: str, version_key: str) -> str:
    """The one identifier rule for every source.

    Built from the source key and the version key, never from the extracted
    text. Re-running a fixed extractor over the same raw bytes must yield the
    same id even though the text and its checksum change, because Hit@5 compares
    retrieved fragments against the sources Demagog cited and an identifier that
    moved between runs would break that comparison.
    """
    digest = hashlib.sha256(f"{source_key}\n{version_key}".encode("utf-8")).hexdigest()
    return f"{source}:{digest}"


def iso_day(timestamp: str) -> str:
    """The calendar day of an RFC 3339 timestamp, e.g. a revision timestamp."""
    cleaned = timestamp.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(cleaned).date().isoformat()


@dataclass
class Document:
    """One frozen version of one source document."""

    id: str
    url: str
    title: str
    published_at: str
    fetched_at: str
    source: str
    domains: list[str]
    source_type: str
    date_kind: str
    content_hash: str
    text: str
    provenance: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def validate(record: Document | dict[str, Any]) -> Document:
    """Raise ContractError on anything the contract forbids.

    Every extractor calls this before writing a line. The check is deliberately
    total rather than a sample: a record that reaches the index without a date
    cannot be given one later, because the evidence for the date lives in the
    page that was parsed.
    """
    if isinstance(record, dict):
        known = {f for f in Document.__dataclass_fields__}
        unknown = set(record) - known
        if unknown:
            raise ContractError(f"nieznane pola: {sorted(unknown)}")
        record = Document(**record)

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ContractError(f"{message} (id={record.id!r})")

    require(record.schema_version == SCHEMA_VERSION,
            f"schema_version musi wynosic {SCHEMA_VERSION}")
    require(bool(record.id) and record.id.startswith(f"{record.source}:"),
            "id musi zaczynac sie od nazwy zrodla")
    require(record.url.startswith("http"), "url musi byc adresem bezwzglednym")
    require(bool(record.title.strip()), "title nie moze byc pusty")
    require(record.source in SOURCES, f"nieznane zrodlo, dozwolone {sorted(SOURCES)}")
    require(record.source_type in SOURCE_TYPES,
            f"nieznany source_type, dozwolone {sorted(SOURCE_TYPES)}")
    require(record.date_kind in DATE_KINDS,
            f"nieznany date_kind, dozwolone {sorted(DATE_KINDS)}")

    # Mandatory publication date. Six GUS pages were excluded on this rule; it
    # holds for every source, so no extractor may weaken it locally.
    require(bool(record.published_at), "brak published_at (missing_published_at)")
    require(bool(ISO_DATE.match(record.published_at)),
            "published_at musi miec format YYYY-MM-DD (invalid_published_at)")
    try:
        date.fromisoformat(record.published_at)
    except ValueError as error:
        raise ContractError(
            f"published_at nie jest data kalendarzowa: {error} (id={record.id!r})"
        ) from None
    require(not record.published_at.endswith("-01-01")
            or record.provenance.get("publication_date", {}).get("method") != "rok",
            "nie wolno dopisywac umownego 01-01 do samego roku")

    require(bool(record.fetched_at), "brak fetched_at")
    require(record.fetched_at.endswith("Z") or "+" in record.fetched_at,
            "fetched_at musi miec jawna strefe czasowa")

    require(bool(record.domains), "domains nie moze byc puste")
    require(len(set(record.domains)) == len(record.domains), "domains zawiera powtorzenia")
    require(record.domains == sorted(record.domains), "domains musi byc posortowane")
    unknown_domains = set(record.domains) - DOMAINS
    require(not unknown_domains, f"nieznane domeny: {sorted(unknown_domains)}")

    require(bool(record.text.strip()), "text nie moze byc pusty")
    require(record.text == normalise_text(record.text),
            "text musi byc znormalizowany (NFC, LF, bez obramowania bialymi znakami)")
    require(bool(SHA256_HEX.match(record.content_hash)),
            "content_hash musi byc pelnym SHA-256 zapisanym malymi znakami")
    require(record.content_hash == content_hash(record.text),
            "content_hash nie zgadza sie z trescia pola text")

    provenance = record.provenance
    for key in ("run_id", "source_key", "version_key", "publication_date"):
        require(key in provenance, f"provenance bez pola {key}")
    for key in ("method", "source_ref", "raw_value"):
        require(key in provenance["publication_date"],
                f"provenance.publication_date bez pola {key}")
    require(record.id == document_id(record.source, provenance["source_key"],
                                     provenance["version_key"]),
            "id nie wynika z source_key i version_key")

    return record
