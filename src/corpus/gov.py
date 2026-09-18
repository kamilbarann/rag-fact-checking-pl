"""Institutional corpus scraper (thesis section 3.2.1).

Stages follow demagog.py: enumerate -> gov_urls.jsonl, fetch -> CachedFetcher,
parse -> gov_records.jsonl. Parsing is entirely offline. The versioned YAML
contains all crawl parameters; each stage also records its effective config::

    python -m src.corpus.gov enumerate --config config/gov.yaml
    python -m src.corpus.gov fetch --config config/gov.yaml
    python -m src.corpus.gov parse --config config/gov.yaml

Reconnaissance, 2026-09-06 (lists and articles inspected through CachedFetcher):
* www.gov.pl/web/{zdrowie,gis,mswia,rcb}/mapa-strony contains the full HTML
  tree, including publications. The apparent sitemap.xml endpoints return the
  portal homepage with HTTP 200, not XML. Select configured subtrees, then their
  leaves. Lists use .art-prev .title a and #js-pagination-page-next; articles
  use article h2, .event-date, .intro and .editor-content.
* pkw.gov.pl/robots.txt advertises /sitemaps/sitemap_1.xml, whose URLs point to
  an unrelated old host. Reject those URLs; use official information/notice
  lists (.first_level_list, .sites). Article content is .desc .default_font;
  its OpenGraph title/URL describe the homepage and must not be trusted.
* www.knf.gov.pl/sitemap.xml mostly lists sections. Notices are discovered on
  /komunikacja/komunikaty; preserve articleId and p_id query parameters.
  Body: .editor; the displayed date is an UPDATE date.
* stat.gov.pl/mapa-strony/ still links to the statistical publication sections.
  Its XML sitemap has obsolete lastmod values. /aktualnosci/ redirects to the
  new portal; use the scoped publication lists on the old portal instead.
  Articles: article.news-module, h2.title, section.block-content, .date.

The document ceiling counts unique selected URLs per institution, including
cached and failed downloads, across all its sections. Discovery has a separate
finite ceiling for maps/lists. Selection follows the cached map/list order and
is not a random sample or a guarantee of full coverage. Fetch/parse reapply the
ceiling before checking cache, so rerunning them cannot advance that window.
Set pobieranie.max_pages_per_institution in YAML; instytucje.<id>.max_pages
overrides it for one institution (zero disables it; null removes the ceiling).
The analogous max_discovery_pages override applies to maps/lists. GUS uses
enumerate_pdfs to inspect publication HTML, including linked archive editions
and indicator tables, and enumerate PDF URLs without fetching binaries.
fetch_status: pending_limit blocks fetch while the researcher chooses a cap.
min_publication_year filters GUS by its actual release date, not the statistical
reference year in titles/archives; unknown dates are reported for offline review.
Section domains are a list and also an acquisition allowlist: empty or missing
domains exclude a section before discovery/fetch. A pending mapping approval
disables that institution. These are corpus metadata, not claim labels.

Fetch also saves linked PDFs for pobieranie.pdf_institutions, including on
already cached pages. PDFs do not consume the HTML page ceiling. Attachment
provenance, download results and the full configuration are journalled to
gov_downloads.jsonl. Extraction of PDF text and corpus-wide near-duplicate
removal remain later offline steps; parse handles HTML and exact duplicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import posixpath
import re
import unicodedata
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import trafilatura

from src.common.dokument import (
    ContractError,
    Document,
    content_hash,
    document_id,
    normalise_text,
    validate,
)
import yaml
from bs4 import BeautifulSoup
from lxml import etree

from src.common.http import CachedFetcher


# Site identities are implementation facts; selection and budgets are in YAML.
SITES = {
    "mz": ("gov", "www.gov.pl", "/web/zdrowie"),
    "gis": ("gov", "www.gov.pl", "/web/gis"),
    "mswia": ("gov", "www.gov.pl", "/web/mswia"),
    "rcb": ("gov", "www.gov.pl", "/web/rcb"),
    "pkw": ("pkw", "pkw.gov.pl", "/"),
    "knf": ("knf", "www.knf.gov.pl", "/"),
    "gus": ("gus", "stat.gov.pl", "/"),
}
DOMAINS = {
    "zdrowie_publiczne", "bezpieczenstwo_panstwa", "procesy_wyborcze",
    "nadzor_finansowy", "ratownictwo_kryzysowe", "ekologia_regulacyjna",
    "instytucje_europejskie",
}
ATTACHMENT = re.compile(r"\.(?:pdf|docx?|xlsx?|csv|ods|odt|zip|rar|pptx?)$", re.I)
ASSET = re.compile(r"\.(?:png|jpe?g|gif|svg|webp|mp[34]|avi|css|js|xml|gz)$", re.I)


def example_config() -> dict[str, Any]:
    """Read the versioned config; section-to-domains decisions live only in YAML."""
    path = Path(__file__).resolve().parents[2] / "config" / "gov.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping; see the config command")
    download = config["pobieranie"]
    for key in ("max_pages_per_institution", "max_discovery_pages_per_institution"):
        _integer(download[key], key)
    for key in ("timeout", "max_retries"):
        _integer(download[key], key, 1)
    delay = download["delay"]
    if type(delay) not in (int, float) or not math.isfinite(delay) or delay < 2:
        raise ValueError("pobieranie.delay must be at least 2 seconds (spec 3.2.1)")
    if download["respect_robots"] is not True:
        raise ValueError("respect_robots must be true (spec 3.2.1)")
    namespace = download["namespace"]
    if not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", namespace):
        raise ValueError("namespace must be a single directory name")
    _integer(config["parsowanie"]["min_chars"], "min_chars", 200)
    for key in ("run_id", "output_dir"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if not isinstance(config["instytucje"], dict) or not config["instytucje"]:
        raise ValueError("instytucje must be a nonempty mapping")
    pdf_institutions = download.get("pdf_institutions", [])
    if not isinstance(pdf_institutions, list) or any(
        key not in config["instytucje"] for key in pdf_institutions
    ):
        raise ValueError("pdf_institutions must list configured institution IDs")
    for institution, spec in config["instytucje"].items():
        if institution not in SITES:
            raise ValueError(f"Unknown institution: {institution}")
        if not isinstance(spec["name"], str) or not spec["name"].strip():
            raise ValueError(f"Missing institution name: {institution}")
        for key in ("max_pages", "max_discovery_pages"):
            if key in spec and spec[key] is not None:
                _integer(spec[key], f"{institution}.{key}")
        if spec.get("fetch_status", "ready") not in {"ready", "pending_limit"}:
            raise ValueError(f"{institution}: invalid fetch_status")
        if type(spec.get("enumerate_pdfs", False)) is not bool:
            raise ValueError(f"{institution}: enumerate_pdfs must be boolean")
        if "min_publication_year" in spec:
            _integer(spec["min_publication_year"], f"{institution}.min_publication_year", 1)
            if spec["min_publication_year"] > 9999:
                raise ValueError("min_publication_year must be a calendar year")
        if spec.get("unknown_publication_date", "retain_for_offline_review") not in {
            "retain_for_offline_review", "exclude",
        }:
            raise ValueError("unknown_publication_date must be retain_for_offline_review or exclude")
        if not isinstance(spec["sitemaps"], list) or not isinstance(spec["sections"], list):
            raise ValueError(f"{institution}: sitemaps and sections must be lists")
        if spec.get("mapping_status", "approved") not in {"approved", "pending_approval"}:
            raise ValueError(f"{institution}: invalid mapping_status")
        section_urls = set()
        for section in spec["sections"]:
            if "domain" in section:
                raise ValueError("Replace scalar domain with domains: [name] in the corpus config")
            domains = section.get("domains", [])
            if not isinstance(domains, list) or any(
                not isinstance(d, str) or d not in DOMAINS for d in domains
            ):
                raise ValueError(f"{institution}: domains must be a list of criterion A domain names")
            if len(domains) != len(set(domains)):
                raise ValueError(f"{institution}: duplicate domain in section {section['url']}")
            url = canonical_url(section["url"])
            if url in section_urls:
                raise ValueError(f"{institution}: duplicate section URL {url}")
            section_urls.add(url)
        for url in spec["sitemaps"] + [s["url"] for s in spec["sections"]]:
            if not isinstance(url, str) or not in_scope(url, institution):
                raise ValueError(f"URL outside institution scope: {url}")
    return config


def fetcher_from_config(config: dict[str, Any]) -> CachedFetcher:
    spec = config["pobieranie"]
    return CachedFetcher(
        namespace=spec["namespace"], cache_root=Path(spec.get("cache_root", "data/raw")),
        delay=spec["delay"], timeout=spec["timeout"], max_retries=spec["max_retries"],
        respect_robots=spec["respect_robots"],
    )


def canonical_url(href: str, base: str = "") -> str | None:
    """Keep document identity (especially KNF articleId), drop tracking/anchors."""
    try:
        parsed = urlsplit(urljoin(base, href.strip()))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return None
        if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
            return None
        path = unquote(parsed.path)
        if "\\" in path or any(c in path for c in "\r\n\0"):
            return None
        path = posixpath.normpath("/" + path.lstrip("/"))
        if parsed.path.endswith("/") and path != "/":
            path += "/"
        query = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                 if not k.lower().startswith("utm_")
                 and k.lower() not in {"fbclid", "gclid", "print", "contrast"}]
        return urlunsplit(("https", parsed.hostname.lower(), path, urlencode(sorted(query)), ""))
    except ValueError:
        return None


def _under(path: str, prefix: str) -> bool:
    return path.rstrip("/") == prefix.rstrip("/") or path.startswith(prefix.rstrip("/") + "/")


def in_scope(url: str, institution: str) -> bool:
    canonical = canonical_url(url)
    if canonical is None:
        return False
    _, host, prefix = SITES[institution]
    parsed = urlsplit(canonical)
    return parsed.hostname == host and _under(parsed.path, prefix)


def _html_url(url: str) -> bool:
    path = urlsplit(url).path
    return not (ATTACHMENT.search(path) or ASSET.search(path) or "/attachment/" in path)


def _active_sections(spec: dict[str, Any]) -> list[dict[str, Any]]:
    if spec.get("mapping_status", "approved") != "approved":
        return []
    return [section for section in spec["sections"] if section.get("domains")]


def _section_for(url: str, spec: dict[str, Any]) -> dict[str, Any] | None:
    """The most specific rule wins, including an explicitly excluded subtree."""
    if spec.get("mapping_status", "approved") != "approved":
        return None
    path = urlsplit(url).path
    sections = [s for s in spec["sections"] if _under(path, urlsplit(s["url"]).path)]
    section = max(sections, key=lambda s: len(s["url"])) if sections else None
    return section if section and section.get("domains") else None


def _document_url(url: str, institution: str, section: dict[str, Any]) -> bool:
    if not in_scope(url, institution) or not _html_url(url):
        return False
    parsed = urlsplit(url)
    if institution == "knf":
        return _under(parsed.path, urlsplit(section["url"]).path) and bool(
            dict(parse_qsl(parsed.query)).get("articleId")
        )
    if parsed.query or parsed.path.rstrip("/") == urlsplit(section["url"]).path.rstrip("/"):
        return False
    if institution == "gus":
        # Publications use numeric .html URLs; indicator tables instead use
        # directories nested under the same mapped section.
        return _under(parsed.path, urlsplit(section["url"]).path) and (
            parsed.path.endswith(".html") or (
                parsed.path.endswith("/") and not parsed.path.rstrip("/").split("/")[-1].isdigit()
            )
        )
    if institution == "pkw":
        return _under(parsed.path, urlsplit(section["url"]).path) and not parsed.path.rstrip("/").split("/")[-1].isdigit()
    return True


@dataclass
class ArchiveEntry:
    url: str
    institution_id: str
    domains: list[str]
    discovered_from: str
    section_url: str
    lastmod: str | None = None
    title: str | None = None
    published_at: str | None = None


def gus_publication_metadata(html: str) -> tuple[str | None, str | None]:
    """Read discovery metadata only, without extracting corpus text.

    Publication tables and short notices use different date markup. Archive
    year headings and years in titles describe data periods, not release dates.
    """
    soup = BeautifulSoup(html, "lxml")
    article = soup.select_one("article.news-module, .page-content > .module")
    if article is None:
        return None, None
    heading = article.select_one("h2.title")
    title = " ".join(heading.get_text(" ", strip=True).split()) if heading else None
    for row in article.select("table tr"):
        cells = row.find_all(["td", "th"], recursive=False)
        if len(cells) >= 2 and cells[0].get_text(" ", strip=True).casefold().rstrip(":") == "data publikacji":
            return title, _date(cells[1].get_text(" "))
    published = article.select_one(".date")
    return title, _date(published.get_text(" ") if published else None)


def _before_publication_floor(entry: ArchiveEntry, spec: dict[str, Any]) -> bool:
    floor = spec.get("min_publication_year")
    return bool(floor and entry.published_at and int(entry.published_at[:4]) < floor)


def _missing_required_publication_date(entry: ArchiveEntry, spec: dict[str, Any]) -> bool:
    return spec.get("unknown_publication_date") == "exclude" and not entry.published_at


def _ceiling(config: dict[str, Any], institution: str) -> int | float:
    limit = config["instytucje"][institution].get(
        "max_pages", config["pobieranie"]["max_pages_per_institution"]
    )
    return math.inf if limit is None else limit


def enumerate_institution(
    fetcher: CachedFetcher, institution: str, config: dict[str, Any],
) -> Iterator[ArchiveEntry]:
    """Walk scoped maps, with bounded list fallback; never download attachments."""
    spec = config["instytucje"][institution]
    limit = _ceiling(config, institution)
    sections = _active_sections(spec)
    if limit == 0 or not sections:
        print(f"  {institution}: skipped (zero limit, no mapped sections, or pending approval)")
        return
    queue = deque((u, "map", None) for u in spec["sitemaps"])
    queue.extend((s["url"], "list", s) for s in sections)
    visited: set[str] = set()
    seen: set[str] = set()
    selected_count = 0
    budget = spec.get("max_discovery_pages", config["pobieranie"]["max_discovery_pages_per_institution"])
    budget = math.inf if budget is None else budget
    while queue and selected_count < limit and len(visited) < budget:
        raw_url, kind, section = queue.popleft()
        url = canonical_url(raw_url)
        if not url or url in visited or not in_scope(url, institution):
            continue
        if institution == "gus" and kind == "list":
            section = _section_for(url, spec)
            if section is None:
                continue
        visited.add(url)
        candidates: list[tuple[str, dict[str, Any], str | None]] = []
        publication_dates: dict[str, str | None] = {}
        try:
            fetcher.fetch(url)
            html = fetcher.read(url)
            if not html:
                raise ValueError("Empty discovery response")
            # XML is parsed without network/entity resolution; an HTML soft-404
            # is never mistaken for a sitemap containing arbitrary portal links.
            root = None
            if kind == "map":
                try:
                    root = etree.fromstring(html.encode("utf-8"), parser=etree.XMLParser(
                        resolve_entities=False, no_network=True,
                    ))
                except etree.XMLSyntaxError:
                    pass
            root_name = etree.QName(root).localname if root is not None else ""
            if root_name in {"sitemapindex", "urlset"}:
                for node in root:
                    loc = node.findtext("{*}loc")
                    link = canonical_url(loc, url) if loc else None
                    if not link or not in_scope(link, institution):
                        continue
                    if root_name == "sitemapindex":
                        queue.append((link, "map", None))
                    else:
                        match = _section_for(link, spec)
                        if match and _document_url(link, institution, match):
                            candidates.append((link, match, node.findtext("{*}lastmod")))
            else:
                soup = BeautifulSoup(html, "lxml")
                if kind == "map" and SITES[institution][0] == "gov":
                    tree = soup.select_one(".site-map")
                    if tree is None:
                        raise ValueError("Missing .site-map; not an institutional sitemap")
                    for match in sections:
                        branch = next((a.find_parent("li") for a in tree.select("a.page-link[href]")
                                       if canonical_url(a["href"], url) == canonical_url(match["url"])), None)
                        if branch is None:
                            continue  # The explicitly configured list is queued as fallback.
                        for anchor in branch.select("a.page-link[href]"):
                            parent = anchor.find_parent("li")
                            if parent.find("ul", recursive=False) is None:
                                candidates.append((anchor["href"], match, None))
                elif kind == "map":
                    # GUS's current HTML sitemap is a directory of sections.
                    # Follow only configured sections, never its navigation links.
                    main = soup.select_one("main, #content, #content-href")
                    if main is None:
                        raise ValueError("Unrecognised HTML sitemap")
                    for anchor in main.select("a[href]"):
                        link = canonical_url(anchor["href"], url)
                        match = _section_for(link, spec) if link else None
                        if match and _document_url(link, institution, match):
                            candidates.append((link, match, None))
                else:
                    profile = SITES[institution][0]
                    selector = {
                        "gov": ".art-prev .title a[href]",
                        "pkw": ".first_level_list a[href]",
                        "knf": 'a[href*="articleId="]',
                        "gus": ".list-module a[href]",
                    }[profile]
                    candidates.extend((a["href"], section, None) for a in soup.select(selector))
                    if profile == "gus":
                        for row in soup.select(".list-module tbody tr"):
                            cells = row.find_all("td", recursive=False)
                            if len(cells) < 4:
                                continue
                            published = _date(cells[3].get_text(" "))
                            for anchor in row.select("a[href]"):
                                link = canonical_url(anchor["href"], url)
                                if link:
                                    publication_dates[link] = published
                    if profile == "pkw":
                        # PKW publishes all numeric page links and no rel=next.
                        pages = soup.select(".sites a[href]")
                    else:
                        pages = soup.select(
                            '#js-pagination-page-next, a[rel="next"], '
                            'a[aria-label="Następna strona"], a.next[href]'
                        )
                    for anchor in pages:
                        link = canonical_url(anchor.get("href", ""), url)
                        if link and _under(urlsplit(link).path, urlsplit(section["url"]).path):
                            queue.append((link, "list", section))
                    # A configured gov section can itself be a substantive page.
                    if profile == "gov" and soup.select_one(".editor-content") and not candidates:
                        candidates.append((url, section, None))
        except Exception as exc:  # A broken sitemap must not disable other institutions.
            print(f"  !! {institution}: {url}: {type(exc).__name__}: {exc}")
            continue
        for href, match, lastmod in candidates:
            link = canonical_url(href, url)
            if not link or link in seen:
                continue
            if institution == "gus":
                match = _section_for(link, spec)
                if match is None:
                    continue
            is_section_article = kind == "list" and link == url and SITES[institution][0] == "gov"
            if not is_section_article and not _document_url(link, institution, match):
                continue
            seen.add(link)
            entry = ArchiveEntry(link, institution, list(match["domains"]), url, match["url"], lastmod)
            entry.published_at = publication_dates.get(link)
            if institution == "gus" and spec.get("min_publication_year") and fetcher.is_cached(link) is True:
                entry.title, entry.published_at = gus_publication_metadata(fetcher.read(link) or "")
            if _before_publication_floor(entry, spec):
                continue
            selected_count += 1
            yield entry
            if selected_count >= limit:
                break
    reason = "document_limit" if selected_count >= limit else "discovery_limit" if queue else "exhausted"
    print(f"  {institution}: {selected_count} documents, {len(visited)} discovery pages, {reason}")


def enumerate_archive(fetcher: CachedFetcher, config: dict[str, Any]) -> list[ArchiveEntry]:
    return [entry for key in config["instytucje"]
            for entry in enumerate_institution(fetcher, key, config)]


@dataclass
class Record:
    id: str
    url: str
    institution_id: str
    institution: str
    domains: list[str]
    discovered_from: str
    section_url: str
    fetched_at: str | None
    layer: str = "pierwotna"
    title: str | None = None
    published_at: str | None = None
    modified_at: str | None = None
    sitemap_lastmod: str | None = None
    text: str = ""
    text_chars: int = 0
    content_hash: str | None = None
    attachments: list[str] = field(default_factory=list)
    skipped_complex_tables: int = 0
    rejected: str | None = None
    duplicate_of: str | None = None


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "\n\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def _date(text: str | None) -> str | None:
    if not text:
        return None
    for pattern, order in [(r"\b(\d{4})-(\d{2})-(\d{2})(?=\b|T)", (1, 2, 3)),
                           (r"\b(\d{2})[.\-](\d{2})[.\-](\d{4})\b", (3, 2, 1))]:
        match = re.search(pattern, text)
        if match:
            try:
                return date(*(int(match[i]) for i in order)).isoformat()
            except ValueError:
                return None
    months = "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split()
    match = re.search(r"\b(\d{1,2})\s+(\w+)\s+(\d{4})\b", text.lower())
    if match and match[2] in months:
        try:
            return date(int(match[3]), months.index(match[2]) + 1, int(match[1])).isoformat()
        except ValueError:
            pass
    return None


def _tables(body: Any) -> int:
    """Replace simple tables with header-labelled rows; omit ambiguous layouts."""
    skipped = 0
    for table in list(body.select("table")):
        rows = [tr.find_all(["th", "td"], recursive=False) for tr in table.select("tr")]
        rows = [row for row in rows if row]
        complex_layout = table.select_one("table") is not None or any(
            str(cell.get(attr, "1")) != "1" for row in rows for cell in row
            for attr in ("rowspan", "colspan")
        )
        if not rows or complex_layout or not any(c.name == "th" for c in rows[0]):
            skipped += 1
            table.decompose()
            continue
        headers = [" ".join(c.get_text(" ", strip=True).split()) for c in rows[0]]
        if (not all(headers) or len(set(headers)) != len(headers)
                or any(len(row) != len(headers) for row in rows[1:])):
            skipped += 1
            table.decompose()
            continue
        replacement = BeautifulSoup("<div></div>", "lxml").div
        caption = table.find("caption")
        if caption:
            replacement.append(caption.extract())
        for row in rows[1:]:
            paragraph = BeautifulSoup("<p></p>", "lxml").p
            paragraph.string = "; ".join(
                f"{header}: {cell.get_text(' ', strip=True)}" for header, cell in zip(headers, row)
            )
            replacement.append(paragraph)
        table.replace_with(replacement)
    return skipped


def parse_article(
    html: str, entry: ArchiveEntry, config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> Record:
    metadata = metadata or {}
    record = Record(
        id=f"{entry.institution_id}-{hashlib.sha256(entry.url.encode()).hexdigest()[:24]}",
        url=entry.url, institution_id=entry.institution_id,
        institution=config["instytucje"][entry.institution_id]["name"],
        domains=list(entry.domains), discovered_from=entry.discovered_from,
        section_url=entry.section_url, fetched_at=metadata.get("fetched_at"),
        sitemap_lastmod=entry.lastmod,
    )
    content_type = metadata.get("content_type", "").split(";")[0].lower().strip()
    if content_type and content_type not in {"text/html", "application/xhtml+xml"}:
        record.rejected = "non_html"
        return record
    soup = BeautifulSoup(html, "lxml")
    language = soup.html.get("lang", "").lower() if soup.html else ""
    if language and language.split("-")[0] != "pl":
        record.rejected = "non_polish"
        return record
    profile = SITES[entry.institution_id][0]
    title_selector, body_selector = {
        "gov": ("article h2", "article .editor-content"),
        "pkw": (".right_side h1", ".right_side .desc .default_font"),
        "knf": ("h1", ".editor"),
        "gus": ("article.news-module h2.title, .page-content > .module h2.title",
                "article.news-module section.block-content, .page-content > .module > .block-content"),
    }[profile]
    title = soup.select_one(title_selector)
    record.title = " ".join(title.get_text(" ", strip=True).split()) if title else None
    body = soup.select_one(body_selector)
    if body is None:
        record.rejected = "missing_article_body"
        return record
    if profile == "gov":
        published = soup.select_one("article .event-date")
        record.published_at = _date(published.get_text(" ") if published else None)
        lead = soup.select_one("article > .intro")
        if lead:
            body.insert(0, lead.extract())
    elif profile == "pkw":
        for row in soup.select(".change_table tr"):
            cells = row.find_all(["td", "th"])
            if len(cells) >= 2:
                label = " ".join(cells[0].get_text(" ").split())
                if "Data utworzenia" in label:
                    record.published_at = _date(cells[1].get_text(" "))
                elif "Data modyfikacji" in label:
                    record.modified_at = _date(cells[1].get_text(" "))
    elif profile == "knf":
        label = body.find_previous_sibling("span")
        if label and "Data aktualizacji" in label.get_text():
            record.modified_at = _date(label.get_text(" "))
    else:
        _, record.published_at = gus_publication_metadata(html)
        if not record.published_at:
            record.rejected = "missing_publication_date"
            return record
    attachment_scope = (soup.select_one("article.article-area__article") or body) if profile == "gov" else body
    anchors = attachment_scope.select("a[href]")
    if profile == "pkw":
        anchors += soup.select(".right_side .downloads a[href]")
    for anchor in anchors:
        # Historical attachment lists and links to archived article versions
        # are navigation, not attachments belonging to the current publication.
        if anchor.find_parent(class_="archive") or anchor.find_parent(class_="article-archive"):
            continue
        link = canonical_url(anchor["href"], entry.url)
        if link and (ATTACHMENT.search(urlsplit(link).path) or "/attachment/" in urlsplit(link).path):
            if link not in record.attachments:
                record.attachments.append(link)
    for node in body.select(
        "script, style, noscript, nav, footer, form, .files, .article-archive, "
        ".date, .change_table, .metric, .social, .attachments"
    ):
        node.decompose()
    for heading in body.select("h1, h2"):
        if heading.get_text(" ", strip=True) == record.title:
            heading.decompose()
    record.skipped_complex_tables = _tables(body)
    extracted = trafilatura.extract(
        "<html><body><article>" + str(body) + "</article></body></html>",
        url=entry.url, include_comments=False, include_tables=False,
        include_links=False, output_format="txt", favor_recall=True,
    )
    record.text = _normalise(extracted or "")
    record.text_chars = len(record.text)
    record.content_hash = hashlib.sha256(record.text.encode("utf-8")).hexdigest() if record.text else None
    if not record.title:
        record.rejected = "missing_title"
    elif record.text_chars < config["parsowanie"]["min_chars"]:
        record.rejected = "too_short"
    return record


def write_jsonl(path: Path, rows: Iterator[dict[str, Any]]) -> None:
    """Replace a stage output only after all rows have been written successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_entries(path: Path) -> Iterator[ArchiveEntry]:
    """Read current manifests and upgrade old scalar metadata offline."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                legacy_domain = row.pop("domain", None)
                if "domains" not in row:
                    row["domains"] = [legacy_domain] if legacy_domain else []
                if not isinstance(row["domains"], list):
                    raise ValueError("Manifest domains must be a list")
                yield ArchiveEntry(**row)


def selected_entries(config: dict[str, Any]) -> Iterator[ArchiveEntry]:
    """Apply scope and the total ceiling before inspecting cache or retry status."""
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    metadata_fetcher = None
    for entry in read_entries(Path(config["output_dir"]) / "gov_urls.jsonl"):
        institution = entry.institution_id
        if institution not in config["instytucje"]:
            continue
        spec = config["instytucje"][institution]
        url = canonical_url(entry.url)
        if institution == "gus":
            section = _section_for(url, spec) if url else None
        else:
            section = next((s for s in _active_sections(spec)
                            if canonical_url(s["url"]) == canonical_url(entry.section_url)), None)
        if (not url or url in seen or not section or not in_scope(url, institution)
                or not _html_url(url)):
            continue
        if not _document_url(url, institution, section) and not (
            SITES[institution][0] == "gov" and url == canonical_url(section["url"])
        ):
            continue
        seen.add(url)
        if counts[institution] >= _ceiling(config, institution):
            continue
        counts[institution] += 1
        entry.url = url
        # Apply the current, approved acquisition map even to legacy manifests.
        # Old cached documents cannot bypass a newly excluded section.
        entry.domains = list(section["domains"])
        entry.section_url = section["url"]
        if institution == "gus":
            metadata_fetcher = metadata_fetcher or fetcher_from_config(config)
            if metadata_fetcher.is_cached(url):
                entry.title, entry.published_at = gus_publication_metadata(metadata_fetcher.read(url) or "")
                if _missing_required_publication_date(entry, spec):
                    continue
            if _before_publication_floor(entry, spec):
                continue
        yield entry


def cmd_enumerate(config: dict[str, Any]) -> None:
    fetcher = fetcher_from_config(config)
    output = Path(config["output_dir"]) / "gov_urls.jsonl"
    run = _run_metadata(config, "enumerate")
    entries = enumerate_archive(fetcher, config)
    if any(spec.get("enumerate_pdfs") for spec in config["instytucje"].values()):
        entries, inventory = enumerate_pdf_inventory(fetcher, config, entries)
        run["pdf_inventory"] = inventory
    write_jsonl(output, (asdict(e) for e in entries))
    run["documents_by_institution"] = dict(Counter(e.institution_id for e in entries))
    run["finished_at"] = datetime.now(timezone.utc).isoformat()
    (output.parent / "gov_enumeration.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"Enumeration {date.today().isoformat()}: {len(entries)} URLs -> {output}")


def enumerate_pdf_inventory(
    fetcher: CachedFetcher, config: dict[str, Any], entries: list[ArchiveEntry],
) -> tuple[list[ArchiveEntry], dict[str, Any]]:
    """Read publication HTML and its archive links; never fetch a PDF here.

    GUS lists contain the latest edition of a series, whose article exposes
    earlier editions. Counting only list links would silently omit the archive.
    Cache the HTML once so the later fetch stage only needs the binary files.
    """
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    queue = deque(e for e in entries if config["instytucje"][e.institution_id].get("enumerate_pdfs"))
    seen = {e.url for e in entries}
    counts = Counter(e.institution_id for e in entries)
    visited: set[str] = set()
    pdfs: dict[str, set[str]] = {}
    errors: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    excluded: dict[str, dict[str, Any]] = {}
    metadata: dict[str, tuple[str | None, str | None]] = {}

    def enrich(entry: ArchiveEntry, html: str | None = None) -> None:
        if html is not None:
            metadata[entry.url] = gus_publication_metadata(html)
        elif entry.url not in metadata and fetcher.is_cached(entry.url):
            metadata[entry.url] = gus_publication_metadata(fetcher.read(entry.url) or "")
        if entry.url in metadata:
            entry.title, entry.published_at = metadata[entry.url]

    def exclude(entry: ArchiveEntry, reason: str = "before_min_publication_year") -> None:
        excluded[entry.url] = {"url": entry.url, "section_url": entry.section_url,
                               "title": entry.title, "published_at": entry.published_at,
                               "reason": reason}

    def report() -> dict[str, Any]:
        sections = []
        for institution, spec in config["instytucje"].items():
            if not spec.get("enumerate_pdfs"):
                continue
            for section in _active_sections(spec):
                urls = {e.url for e in entries if e.institution_id == institution
                        and e.section_url == section["url"]}
                sections.append({"institution_id": institution, "section_url": section["url"],
                                 "name": section.get("name", section["url"]),
                                 "domains": section["domains"], "html": len(urls),
                                 "html_inspected": len(urls & visited),
                                 "pdf": len(pdfs.get(section["url"], set()))})
                phrase = section.get("title_audit_phrase")
                if phrase:
                    sections[-1]["title_audit_phrase"] = phrase
                    sections[-1]["title_matches"] = [
                        {"url": e.url, "title": e.title, "published_at": e.published_at}
                        for e in entries if e.url in urls and e.title
                        and re.search(r"\b" + re.escape(phrase) + r"\b", e.title, re.I)
                    ]
        return {"sections": sections, "html_inspected": len(visited), "html_pending": len(queue),
                "pdf_unique": len(set().union(*pdfs.values())) if pdfs else 0,
                "errors": errors, "binary_downloads": 0,
                "min_publication_year": {k: s.get("min_publication_year")
                                         for k, s in config["instytucje"].items()},
                "excluded_before_year": [e for e in excluded.values()
                                         if e["reason"] == "before_min_publication_year"],
                "excluded_missing_publication_date": [e for e in excluded.values()
                                                      if e["reason"] == "missing_publication_date"],
                "publication_date_unknown": [e.url for e in entries if e.url in visited and not e.published_at]}

    with (output / "gov_pdf_discovery.jsonl").open("w", encoding="utf-8") as journal:
        while queue:
            entry = queue.popleft()
            spec = config["instytucje"][entry.institution_id]
            try:
                enrich(entry)
                if _before_publication_floor(entry, spec):
                    exclude(entry)
                    entries.remove(entry)
                    continue
                fetcher.fetch(entry.url)
                html = fetcher.read(entry.url)
                if not html:
                    raise ValueError("Empty publication HTML")
                soup = BeautifulSoup(html, "lxml")
                article = soup.select_one("article.news-module, .page-content > .module")
                if article is None:
                    raise ValueError("Missing GUS publication body")
                enrich(entry, html)
                if _before_publication_floor(entry, spec):
                    exclude(entry)
                    entries.remove(entry)
                    continue
                visited.add(entry.url)
                missing_date = _missing_required_publication_date(entry, spec)
                if missing_date:
                    exclude(entry, "missing_publication_date")
                    entries.remove(entry)
                for url in ([] if missing_date else pdf_urls(html, entry)):
                    pdfs.setdefault(entry.section_url, set()).add(url)
                    rows.append({"url": url, "kind": "pdf", "parent_url": entry.url,
                                 "institution_id": entry.institution_id,
                                 "section_url": entry.section_url, "domains": list(entry.domains)})
                # An undated index can link to dated publications. Discover
                # those without admitting the index or its PDFs to the corpus.
                for anchor in article.select("a[href]"):
                    url = canonical_url(anchor["href"], entry.url)
                    if not url or url in seen:
                        continue
                    section = _section_for(url, spec)
                    if not section or not _document_url(url, entry.institution_id, section):
                        continue
                    if counts[entry.institution_id] >= _ceiling(config, entry.institution_id):
                        continue
                    seen.add(url)
                    counts[entry.institution_id] += 1
                    child = ArchiveEntry(url, entry.institution_id, list(section["domains"]),
                                         entry.url, section["url"])
                    enrich(child)
                    if _before_publication_floor(child, spec):
                        exclude(child)
                        continue
                    entries.append(child)
                    queue.append(child)
                journal.write(json.dumps({"url": entry.url, "status": "inspected"}) + "\n")
            except Exception as exc:
                failure = {"url": entry.url, "error": f"{type(exc).__name__}: {exc}"}
                errors.append(failure)
                journal.write(json.dumps(failure) + "\n")
                print(f"  !! PDF inventory: {failure}", flush=True)
            journal.flush()
            if (len(visited) + len(errors)) % 25 == 0:
                state = report()
                (output / "gov_inventory_progress.json").write_text(
                    json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  PDF inventory: {len(visited)} HTML inspected, {len(queue)} pending, "
                      f"{state['pdf_unique']} PDF URLs, {len(errors)} errors", flush=True)
    write_jsonl(output / "gov_pdf_urls.jsonl", iter(rows))
    write_jsonl(output / "gov_date_exclusions.jsonl", iter(excluded.values()))
    result = report()
    (output / "gov_inventory_progress.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries, result


def _run_metadata(config: dict[str, Any], stage: str) -> dict[str, Any]:
    """Freeze effective parameters and source checksums alongside each stage."""
    http_source = Path(__file__).resolve().parents[1] / "common" / "http.py"
    return {
        "record_type": "run", "schema_version": 2,
        "stage": stage, "run_id": config["run_id"],
        "started_at": datetime.now(timezone.utc).isoformat(), "config": config,
        "source_sha256": {
            "src/corpus/gov.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "src/common/http.py": hashlib.sha256(http_source.read_bytes()).hexdigest(),
        },
    }


def pdf_urls(html: str, entry: ArchiveEntry) -> list[str]:
    """Discover PDFs without running text extraction or applying its length filter.

    GUS often publishes only a short abstract beside its PDF. Archive download
    links within that publication are retained too: downloading them now keeps
    later offline selection possible. External sites and article navigation
    never expand the crawl. File URLs without an extension can identify a PDF
    via their link's type/download attributes or visible filename.
    """
    soup = BeautifulSoup(html, "lxml")
    profile = SITES[entry.institution_id][0]
    selector = {
        "gov": "article.article-area__article",
        "pkw": ".right_side .desc, .right_side .downloads",
        "knf": ".editor",
        "gus": "article.news-module, .page-content > .module",
    }[profile]
    urls: list[str] = []
    for container in soup.select(selector):
        for anchor in container.select("a[href]"):
            link = canonical_url(anchor["href"], entry.url)
            if not link or urlsplit(link).hostname != SITES[entry.institution_id][1]:
                continue
            path = urlsplit(link).path.lower()
            is_pdf = path.endswith(".pdf") or anchor.get("type", "").lower() == "application/pdf"
            if not is_pdf and ("/attachment/" in path or "/download/" in path):
                label = " ".join([anchor.get("download", ""), anchor.get("aria-label", ""),
                                  anchor.get("title", ""), anchor.get_text(" ", strip=True)])
                is_pdf = re.search(r"\bpdf\b", label, re.I) is not None
            if is_pdf and link not in urls:
                urls.append(link)
    return urls


def cmd_fetch(config: dict[str, Any]) -> None:
    fetcher = fetcher_from_config(config)
    counts: Counter[str] = Counter()
    pdf_results: dict[str, dict[str, Any]] = {}
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    # Append and flush after every resource: a stopped crawl keeps its history.
    with (output / "gov_downloads.jsonl").open("a", encoding="utf-8") as journal:
        def log(row: dict[str, Any]) -> None:
            journal.write(json.dumps(row, ensure_ascii=False) + "\n")
            journal.flush()

        def download(url: str, kind: str) -> dict[str, Any]:
            result: dict[str, Any] = {"url": url, "kind": kind}
            try:
                cached = fetcher.is_cached(url)
                if not cached:
                    fetcher.fetch(url)
                body, meta_path = fetcher.paths(url)
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                result.update(
                    status="cached" if cached else "fetched", cache_file=str(body),
                    fetched_at=meta.get("fetched_at"), content_type=meta.get("content_type"),
                    size_bytes=body.stat().st_size, sha256=meta.get("sha256"),
                )
                if kind == "pdf":
                    # Preserve the response even if the site returned a soft-404;
                    # report it as unusable instead of counting HTML as a PDF.
                    with body.open("rb") as handle:
                        if b"%PDF-" not in handle.read(1024):
                            result["status"] = "not_pdf"
                prefix = "pdf_" if kind == "pdf" else ""
                counts[prefix + result["status"]] += 1
            except Exception as exc:
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                counts["pdf_failed" if kind == "pdf" else "failed"] += 1
                print(f"  !! {url}: {result['error']}", flush=True)
            return result

        log(_run_metadata(config, "fetch"))
        for index, entry in enumerate(selected_entries(config), 1):
            if config["instytucje"][entry.institution_id].get("fetch_status") == "pending_limit":
                continue
            provenance = {
                "record_type": "download", "run_id": config["run_id"],
                "institution_id": entry.institution_id,
                "institution": config["instytucje"][entry.institution_id]["name"],
                "domains": list(entry.domains), "section_url": entry.section_url,
                "discovered_from": entry.discovered_from,
            }
            result = download(entry.url, "html")
            log({**provenance, **result})
            if result["status"] != "failed" and entry.institution_id == "gus":
                try:
                    entry.title, entry.published_at = gus_publication_metadata(fetcher.read(entry.url) or "")
                except Exception as exc:
                    counts["publication_date_check_failed"] += 1
                    log({**provenance, "url": entry.url, "status": "publication_date_check_failed",
                         "error": f"{type(exc).__name__}: {exc}"})
                    continue
                if _before_publication_floor(entry, config["instytucje"]["gus"]):
                    counts["before_min_publication_year"] += 1
                    log({**provenance, "url": entry.url, "status": "before_min_publication_year",
                         "published_at": entry.published_at})
                    continue
                if _missing_required_publication_date(entry, config["instytucje"]["gus"]):
                    counts["missing_publication_date"] += 1
                    log({**provenance, "url": entry.url, "status": "missing_publication_date"})
                    continue
                provenance["published_at"] = entry.published_at
            if (result["status"] != "failed"
                    and entry.institution_id in config["pobieranie"].get("pdf_institutions", [])):
                try:
                    links = pdf_urls(fetcher.read(entry.url), entry)
                    for url in links:
                        if url not in pdf_results:
                            pdf_results[url] = download(url, "pdf")
                        log({**provenance, **pdf_results[url], "parent_url": entry.url})
                except Exception as exc:
                    counts["pdf_discovery_failed"] += 1
                    log({**provenance, "url": entry.url, "status": "pdf_discovery_failed",
                         "error": f"{type(exc).__name__}: {exc}"})
                    print(f"  !! PDF discovery: {entry.url}: {exc}", flush=True)
            if index % 25 == 0:
                print(f"  Fetch progress: {index} HTML pages; {dict(counts)}", flush=True)
        log({"record_type": "summary", "counts": dict(counts),
             "finished_at": datetime.now(timezone.utc).isoformat()})
    print("Fetch:", dict(counts))


def cmd_parse(config: dict[str, Any]) -> None:
    fetcher = fetcher_from_config(config)
    run = _run_metadata(config, "parse")
    counts: Counter[str] = Counter()
    hashes: dict[str, str] = {}

    def records() -> Iterator[dict[str, Any]]:
        for entry in selected_entries(config):
            if not fetcher.is_cached(entry.url):
                counts["not_cached"] += 1
                continue
            try:
                _, metadata_path = fetcher.paths(entry.url)
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                record = parse_article(fetcher.read(entry.url), entry, config, metadata)
            except Exception as exc:
                counts["parse_error"] += 1
                print(f"  !! {entry.url}: {type(exc).__name__}: {exc}")
                continue
            if record.rejected is None and record.content_hash in hashes:
                record.rejected = "exact_duplicate"
                record.duplicate_of = hashes[record.content_hash]
            elif record.rejected is None:
                hashes[record.content_hash] = record.id
            counts[record.rejected or "accepted"] += 1
            yield asdict(record)

    output = Path(config["output_dir"]) / "gov_records.jsonl"
    write_jsonl(output, records())
    run.update(counts=dict(counts), finished_at=datetime.now(timezone.utc).isoformat())
    (output.parent / "gov_parse.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("Parse:", dict(counts), "->", output)



# --------------------------------------------------------------------------- #
# migration to the shared corpus contract (docs/format_dokumentu.md)
# --------------------------------------------------------------------------- #
# Record above predates the contract and tolerates published_at = None. The
# contract does not: a document without a publication date is held out of the
# indexed corpus and registered, never given a substitute value. Six GUS pages
# were excluded on exactly this rule, and it holds for every source.

PUBLICATION_METHOD = {
    "gov": ("article .event-date", "event_date"),
    "pkw": (".change_table Data utworzenia", "change_table_created"),
    "gus": ("article .date", "gus_publication_metadata"),
    "knf": ("", "brak"),
}


def _zone_aware(stamp: str | None) -> str | None:
    """Give an old naive cache timestamp the run machine's zone, explicitly.

    The contract forbids turning a local clock reading into UTC by appending a
    Z. Entries written after this change already carry an offset.
    """
    if not stamp:
        return None
    if stamp.endswith("Z") or "+" in stamp[10:]:
        return stamp
    return datetime.fromisoformat(stamp).astimezone().isoformat(timespec="seconds")


def to_document(row: dict[str, Any], config: dict[str, Any],
                fetcher: CachedFetcher) -> tuple[Document | None, str | None]:
    """One parsed Record as a corpus document, or a reason it cannot be one."""
    if row.get("rejected"):
        return None, row["rejected"]

    profile = SITES[row["institution_id"]][0]
    _, meta_path = fetcher.paths(row["url"])
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except OSError:
        return None, "missing_cache_metadata"

    # A publication date when the page states one; otherwise the update date,
    # labelled as such. An update date is not invented, and for the purpose the
    # date serves -- telling the reader how old the evidence is -- it is
    # informative. KNF publishes nothing else, and under the earlier rule that
    # cost the whole primary layer of the financial-supervision domain.
    published = row.get("published_at")
    date_kind = "publikacja"
    if not published:
        published = row.get("modified_at")
        date_kind = "aktualizacja"
    if not published:
        return None, "missing_any_date"

    fetched = _zone_aware(row.get("fetched_at") or meta.get("fetched_at"))
    if not fetched:
        return None, "missing_fetched_at"

    source_key = row["url"]
    version_key = meta.get("sha256") or ""
    if not version_key:
        return None, "missing_raw_sha256"

    text = normalise_text(row.get("text") or "")
    selector, method = PUBLICATION_METHOD[profile]
    if date_kind == "aktualizacja":
        selector, method = "Data aktualizacji", "page_update_date"
    document = Document(
        id=document_id(row["institution_id"], source_key, version_key),
        url=row["url"],
        title=(row.get("title") or "").strip(),
        published_at=published,
        fetched_at=fetched,
        source=row["institution_id"],
        domains=sorted(set(row.get("domains") or [])),
        source_type="html",
        date_kind=date_kind,
        content_hash=content_hash(text),
        text=text,
        provenance={
            "run_id": config.get("run_id", "gov"),
            "source_key": source_key,
            "version_key": version_key,
            "publication_date": {
                "kind": date_kind,
                "method": method,
                "source_ref": f"{row['url']} ({selector})" if selector else row["url"],
                "raw_value": published,
            },
            "raw_sha256": version_key,
            "cache_file": meta.get("body_file", ""),
            "section_url": row.get("section_url", ""),
            "institution": row.get("institution", ""),
            "discovered_from": row.get("discovered_from", ""),
            "attachments": row.get("attachments", []),
            "skipped_complex_tables": row.get("skipped_complex_tables", 0),
        },
    )
    try:
        validate(document)
    except ContractError as error:
        return None, f"contract: {error}"
    return document, None


def cmd_dokumenty(config: dict[str, Any]) -> None:
    """Turn gov_records.jsonl into the shared contract, per source.

    Deduplication happens here as well as in parse, because the contract's
    content_hash is taken over the normalised text and two records whose raw
    text differed only in whitespace collapse to one document.
    """
    fetcher = fetcher_from_config(config)
    output_dir = Path(config["output_dir"])
    records_path = output_dir / "gov_records.jsonl"
    if not records_path.exists():
        raise SystemExit(f"brak {records_path}, uruchom najpierw etap parse")

    accepted: Counter[str] = Counter()
    refused: Counter[str] = Counter()
    by_reason: Counter[str] = Counter()
    seen: dict[str, str] = {}
    problems: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []

    with records_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            document, reason = to_document(row, config, fetcher)
            if document is None:
                refused[row["institution_id"]] += 1
                by_reason[reason.split(":")[0]] += 1
                if not str(reason).startswith(("too_short", "exact_duplicate")):
                    problems.append({"url": row["url"], "zrodlo": row["institution_id"],
                                     "powod": reason})
                continue
            if document.content_hash in seen:
                refused[document.source] += 1
                by_reason["duplicate_after_normalisation"] += 1
                continue
            seen[document.content_hash] = document.id
            accepted[document.source] += 1
            documents.append(document.to_json())

    write_jsonl(output_dir / "gov_documents.jsonl", iter(documents))
    if problems:
        write_jsonl(output_dir / "gov_problemy.jsonl", iter(problems))

    print(f"\n  {'zrodlo':10}{'w kontrakcie':>14}{'odrzucone':>12}")
    for source in sorted(set(accepted) | set(refused)):
        print(f"  {source:10}{accepted[source]:>14}{refused[source]:>12}")
    print(f"  {'RAZEM':10}{sum(accepted.values()):>14}{sum(refused.values()):>12}")
    print("\n  powody odrzucenia:")
    for reason, count in by_reason.most_common():
        print(f"     {reason:34} {count:>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["config", "enumerate", "fetch", "parse", "dokumenty"])
    parser.add_argument("--config", help="YAML configuration (required for crawl/parse stages)")
    parser.add_argument("--institution", choices=SITES, help="Run only this institution")
    parser.add_argument("--output-dir", help="Separate manifests for a selected institution")
    args = parser.parse_args()
    if args.stage == "config":
        print(yaml.safe_dump(example_config(), allow_unicode=True, sort_keys=False), end="")
        return
    if not args.config:
        parser.error("--config is required; use the config command to print an example")
    try:
        config = load_config(args.config)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.institution:
        if args.institution not in config["instytucje"]:
            parser.error("Institution is not configured")
        config["instytucje"] = {args.institution: config["instytucje"][args.institution]}
        config["pobieranie"]["pdf_institutions"] = [
            key for key in config["pobieranie"].get("pdf_institutions", []) if key == args.institution
        ]
    if args.output_dir:
        config["output_dir"] = args.output_dir
    {"enumerate": cmd_enumerate, "fetch": cmd_fetch, "parse": cmd_parse,
     "dokumenty": cmd_dokumenty}[args.stage](config)


if __name__ == "__main__":
    main()
