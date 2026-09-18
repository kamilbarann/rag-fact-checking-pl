"""Extracts GUS publications from cached PDFs into the corpus contract.

    python -m src.corpus.gus_pdf

The text layer is read with pypdf and capped at the configured number of
characters counted from the start of the file. GUS publications open with the
substantive commentary and continue into tables, so the cap keeps the evidential
part and drops the tabular one, which section 3.2.1 excludes anyway for
multi-level headers. The earlier rule of excluding whole files above a size was
withdrawn: inspection of titles showed it cut through ordinary thematic
publications rather than separating yearbooks.

The publication date is taken from the first lines of the extracted text, where
GUS prints it next to the "INFORMACJE SYGNALNE" banner. That is the date of the
publication itself. Where it is absent, the date of the page that links the file
is used instead and labelled as what it is. Where neither exists, the file is
excluded and counted, never given an invented date.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pypdf import PdfReader

from src.common.dokument import (
    ContractError,
    Document,
    content_hash,
    document_id,
    normalise_text,
    validate,
)

CONFIG_PATH = Path("config/gus_pdf.yaml")
CACHE = Path("data/raw/gov")

# GUS prints the date in the opening block, as 24.06.2021 or 2021-06-24.
DATE_IN_TEXT = re.compile(r"\b(\d{2})\.(\d{2})\.(\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def cache_index() -> dict[str, dict[str, Any]]:
    """Cached PDFs by file name, with the URL and checksum from the metadata."""
    index: dict[str, dict[str, Any]] = {}
    for path in CACHE.glob("*.json"):
        if path.name.endswith(".body.json"):
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("body_file", "").endswith(".pdf"):
            index[meta["body_file"]] = meta
    return index


def parent_dates(paths: list[str]) -> dict[str, tuple[str, str, str]]:
    """The date of the publication page that links each PDF.

    Read from the download manifests, which record `parent_url` and
    `published_at` on the PDF's own row. Looking the PDF's address up among page
    addresses instead, as an earlier version did, can never match: they are
    different URLs, and the fallback silently found nothing.

    Used only when the file itself carries no date, and the kind of date travels
    with it so the fragment header cannot present one kind as the other.
    """
    dates: dict[str, tuple[str, str, str]] = {}
    for path in paths:
        file = Path(path)
        if not file.exists():
            continue
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("record_type") != "download":
                    continue
                published = row.get("published_at")
                if row.get("url", "").endswith(".pdf") and published:
                    dates[row["url"]] = (published, "publikacja",
                                         row.get("parent_url") or row.get("section_url", ""))
    return dates


def read_text(path: Path, cap: int) -> tuple[str, int]:
    """The text layer, capped from the start of the file. Returns text and pages."""
    reader = PdfReader(str(path))
    parts: list[str] = []
    total = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        parts.append(text)
        total += len(text)
        if total >= cap:
            break
    return "\n".join(parts)[:cap], len(reader.pages)


def date_from_text(text: str, lines: int) -> str | None:
    """The date GUS prints in the opening block, if it is there."""
    head = "\n".join(text.splitlines()[:lines])
    match = DATE_IN_TEXT.search(head)
    if not match:
        return None
    day, month, year, iso_year, iso_month, iso_day = match.groups()
    try:
        if year:
            return datetime(int(year), int(month), int(day)).date().isoformat()
        return datetime(int(iso_year), int(iso_month), int(iso_day)).date().isoformat()
    except ValueError:
        return None


def build(config: dict[str, Any]) -> None:
    spec = config["ekstrakcja"]
    cap = int(spec["limit_znakow"])
    index = cache_index()
    fallback = parent_dates(config["manifesty_stron"])
    domains = sorted(config["domeny"])

    counts: Counter[str] = Counter()
    documents: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []

    for name, meta in sorted(index.items()):
        url = meta["url"]
        if config["tylko_host"] not in url:
            continue
        counts["plikow"] += 1
        try:
            text, pages = read_text(CACHE / name, cap)
        except Exception as error:
            counts["blad_odczytu"] += 1
            problems.append({"url": url, "powod": f"{type(error).__name__}: {error}"})
            continue

        text = normalise_text(text)
        if len(text) < int(spec["min_znakow"]):
            counts["ponizej_progu"] += 1
            problems.append({"url": url, "powod": "ponizej_progu_dlugosci"})
            continue

        published = date_from_text(text, int(spec["wierszy_naglowka"]))
        kind, method, reference = "publikacja", "pierwsze_wiersze_tekstu", url
        if not published:
            published, kind, parent = fallback.get(url, (None, "", ""))
            method, reference = "strona_nadrzedna", parent
        if not published:
            counts["bez_daty_wykluczone"] += 1
            problems.append({"url": url, "powod": "missing_any_date"})
            continue
        counts[f"data_{method}"] += 1

        title = Path(url).name.replace("_w_formacie_pdf.pdf", "").replace(".pdf", "")
        title = title.replace("_", " ").strip() or url
        version_key = meta.get("sha256") or ""
        if not version_key:
            counts["bez_sumy"] += 1
            problems.append({"url": url, "powod": "missing_raw_sha256"})
            continue

        fetched = meta.get("fetched_at", "")
        if fetched and not (fetched.endswith("Z") or "+" in fetched[10:]):
            fetched = datetime.fromisoformat(fetched).astimezone().isoformat(timespec="seconds")

        document = Document(
            id=document_id("gus", url, version_key),
            url=url, title=title, published_at=published, fetched_at=fetched,
            source="gus", domains=domains, source_type="pdf", date_kind=kind,
            content_hash=content_hash(text), text=text,
            provenance={
                "run_id": config["id_przebiegu"],
                "source_key": url,
                "version_key": version_key,
                "publication_date": {"kind": kind, "method": method,
                                     "source_ref": reference or url,
                                     "raw_value": published},
                "raw_sha256": version_key,
                "cache_file": name,
                "stron_w_pliku": pages,
                "limit_znakow": cap,
                "obciete": len(text) >= cap,
            },
        )
        try:
            validate(document)
        except ContractError as error:
            counts["odrzucone_przez_kontrakt"] += 1
            problems.append({"url": url, "powod": f"contract: {error}"})
            continue
        counts["zapisanych"] += 1
        documents.append(document.to_json())

    out = Path(config["wyjscie"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in documents:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if problems:
        Path(config["problemy"]).write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in problems), encoding="utf-8")

    print("\n  lejek PDF GUS:")
    for key in ("plikow", "blad_odczytu", "ponizej_progu", "bez_sumy",
                "data_pierwsze_wiersze_tekstu", "data_strona_nadrzedna",
                "bez_daty_wykluczone", "odrzucone_przez_kontrakt", "zapisanych"):
        print(f"     {key:32} {counts[key]:>7}")
    obcietych = sum(1 for d in documents if d["provenance"]["obciete"])
    print(f"     {'w tym obcietych limitem':32} {obcietych:>7}")
    print(f"\n  {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    build(load_config(args.config))


if __name__ == "__main__":
    main()
