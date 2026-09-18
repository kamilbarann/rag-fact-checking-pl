"""Scraper for the Demagog fact-check archive (thesis section 3.3.1).

Three separate stages, each resumable:

    enumerate  sitemaps          -> data/corpus/demagog_urls.jsonl
    fetch      urls              -> data/raw/demagog/ (via CachedFetcher)
    parse      cached pages      -> data/corpus/demagog_records.jsonl

The stages are separate on purpose. Enumeration and fetching touch the network;
parsing never does, so a parser bug costs a re-parse and not a re-crawl.

The archive has two parts, kept apart throughout because they document claims of
different origin: `fake_news` (analyses of false content circulating on social
media) and `wypowiedzi` (assessments of public figures' statements). Each record
carries the part twice over, once from the URL segment and once from the sitemap
family it was enumerated from, and the two are asserted to agree.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import yaml
from bs4 import BeautifulSoup
from lxml import etree

from src.common.http import CachedFetcher

SITEMAP_NS = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}

PARTS = ("fake_news", "wypowiedzi")

OUT_DIR = Path("data/corpus")
URLS_PATH = OUT_DIR / "demagog_urls.jsonl"
RECORDS_PATH = OUT_DIR / "demagog_records.jsonl"
TOPICS_PATH = OUT_DIR / "demagog_topics.json"

# --------------------------------------------------------------------------- #
# language of the claim
# --------------------------------------------------------------------------- #
# The archive holds analyses written in Russian, Ukrainian and English under the
# Polish path, without an /en/ or /ua/ prefix and with lang="pl-PL", so neither
# the URL nor the lang attribute identifies them. The decision is therefore made
# on the text of the claim itself.

# Cyrillic, Greek, Hebrew, Arabic and CJK. Any of these settles the question.
NON_LATIN = re.compile(r"[Ͱ-ۿЀ-ӿ一-鿿]")

# Letters that occur in Polish and in almost nothing else it could be confused
# with. "ó" is left out on purpose: it is common across several languages.
POLISH_LETTERS = set("ąćęłńśźż")

# Function words that are frequent in Polish and absent from English. Ambiguous
# short forms ("to", "a", "i", "o", "ma", "by", "no") are deliberately excluded,
# because they are also English words and would vouch for an English sentence.
POLISH_MARKERS = frozenset("""
w z na nie że się do jest od po za jak przez dla są był była było były być
który która które którzy tego tym tych przy oraz lub ale czy już tylko jego
jej ich też nas nam gdy gdzie kiedy wszyscy wszystkie ponad między podczas
roku lat proc mln tys nad pod bez oraz jeszcze bardzo można niż aby żeby
sie nia jako wobec wedlug według także
""".split())

ENGLISH_MARKERS = frozenset("""
the of and is are was were this that with from has have been will not it in on
for by to a an he she they we you said says according there their his her its
""".split())

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def claim_is_polish(text: str) -> bool:
    """Decides whether a claim is written in Polish.

    Deliberately two-sided: a claim is rejected only when there is positive
    evidence of another language, never merely for lacking Polish evidence.
    A short Polish claim such as "Donald Tusk sprzedaje gaz" carries neither a
    Polish function word nor a Polish letter, and refusing it on that absence
    would throw away good records.
    """
    if not text:
        return True
    if NON_LATIN.search(text):
        return False

    words = [w.lower() for w in WORD.findall(text)]
    polish_evidence = sum(1 for w in words if w in POLISH_MARKERS)
    if any(ch in POLISH_LETTERS for ch in text.lower()):
        polish_evidence += 1
    english_evidence = sum(1 for w in words if w in ENGLISH_MARKERS)

    if polish_evidence:
        return True
    return english_evidence < 2

ICON_SLUG = re.compile(r"icons/evaluation/icon_([a-z0-9_-]+)\.svg")


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #


def load_config(path: str | Path = "config/demagog.yaml") -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    domains_path = Path(config["domeny_plik"])
    config["domeny_cfg"] = yaml.safe_load(domains_path.read_text(encoding="utf-8"))
    config["kategoria_do_domen"] = invert_candidate_categories(config["domeny_cfg"])
    return config


def invert_candidate_categories(domains_cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Turns domain -> candidate categories into category -> candidate domains.

    The config is written the way it is read methodologically: for each domain,
    the portal categories under which its claims may have been filed. The parser
    needs the reverse, because it works from an article's tags. A category
    pointing at several domains is expected — step one only decides whether the
    record enters manual review at all, and step two assigns exactly one domain.
    """
    inverted: dict[str, list[str]] = {}
    for domain, spec in domains_cfg["domeny"].items():
        for category in spec.get("kategorie_kandydujace") or []:
            inverted.setdefault(category, []).append(domain)
    return inverted


def fetcher_from_config(config: dict[str, Any]) -> CachedFetcher:
    section = config["pobieranie"]
    return CachedFetcher(
        namespace=section["namespace"],
        delay=section["delay"],
        timeout=section["timeout"],
        max_retries=section["max_retries"],
        respect_robots=section["respect_robots"],
    )


# --------------------------------------------------------------------------- #
# stage 1: enumeration
# --------------------------------------------------------------------------- #


@dataclass
class ArchiveEntry:
    """One article URL as found in a sitemap, before anything was downloaded."""

    url: str
    slug: str
    part_from_url: str
    part_from_sitemap: str
    sitemap_file: str
    lastmod: str

    @property
    def part_agrees(self) -> bool:
        return self.part_from_url == self.part_from_sitemap


def _sitemap_family(sitemap_url: str) -> str | None:
    """Returns the archive part a sitemap file belongs to, e.g. wypowiedzi."""
    name = sitemap_url.rstrip("/").split("/")[-1]
    family = name.split("-sitemap")[0]
    return family if family in PARTS else None


def _article_parts(url: str) -> tuple[str, str] | None:
    """Splits an article URL into (part, slug), or None when it is not an article.

    Rejects the archive index pages themselves and the /en/ and /ua/ subsites.
    """
    path = urlparse(url).path.strip("/").split("/")
    if len(path) != 2 or path[0] not in PARTS or not path[1]:
        return None
    return path[0], path[1]


def read_sitemap_index(fetcher: CachedFetcher, index_url: str) -> list[str]:
    """Returns the sitemap files that hold archive articles."""
    fetcher.fetch(index_url)
    root = etree.fromstring(fetcher.read(index_url).encode("utf-8"))
    urls = [e.findtext("s:loc", namespaces=SITEMAP_NS) for e in root.findall("s:sitemap", SITEMAP_NS)]
    return [u for u in urls if u and _sitemap_family(u)]


def enumerate_archive(fetcher: CachedFetcher, config: dict[str, Any]) -> list[ArchiveEntry]:
    """Walks the sitemaps and returns every article URL in both archive parts."""
    index_url = config["zrodlo"]["sitemap_index"]
    entries: list[ArchiveEntry] = []
    seen: set[str] = set()

    for sitemap_url in read_sitemap_index(fetcher, index_url):
        family = _sitemap_family(sitemap_url)
        fetcher.fetch(sitemap_url)
        # Parsed with lxml rather than a regex: xhtml:link elements sit between
        # <loc> and <lastmod>, which a naive pattern silently skips over.
        root = etree.fromstring(fetcher.read(sitemap_url).encode("utf-8"))
        for node in root.findall("s:url", SITEMAP_NS):
            url = node.findtext("s:loc", namespaces=SITEMAP_NS)
            if not url:
                continue
            split = _article_parts(url)
            if split is None or url in seen:
                continue
            seen.add(url)
            part, slug = split
            entries.append(
                ArchiveEntry(
                    url=url,
                    slug=slug,
                    part_from_url=part,
                    part_from_sitemap=family,
                    sitemap_file=sitemap_url.rstrip("/").split("/")[-1],
                    lastmod=(node.findtext("s:lastmod", namespaces=SITEMAP_NS) or "")[:10],
                )
            )
    return entries


def build_topic_parents(fetcher: CachedFetcher, host: str) -> dict[str, str]:
    """Maps a topic leaf slug to its top-level parent slug.

    Article pages carry flat leaf slugs (`koronawirus`), while the hierarchy
    (`zdrowie/koronawirus`) exists only in the topic sitemap.
    """
    url = f"{host}/tematy-sitemap.xml"
    fetcher.fetch(url)
    root = etree.fromstring(fetcher.read(url).encode("utf-8"))
    parents: dict[str, str] = {}
    for node in root.findall("s:url", SITEMAP_NS):
        loc = node.findtext("s:loc", namespaces=SITEMAP_NS) or ""
        if "/tematy/" not in loc or "/en/" in loc or "/ua/" in loc:
            continue
        path = loc.split("/tematy/")[1].strip("/")
        if not path:
            continue
        segments = path.split("/")
        parents[segments[-1]] = segments[0]
    return parents


def keep_for_download(entry: ArchiveEntry, config: dict[str, Any]) -> bool:
    """One-sided prefilter on sitemap lastmod.

    lastmod is a modification date and can fall years after publication, so it
    can only rule an article out: lastmod before the range start guarantees that
    publication is too. Everything else has to be fetched and dated from JSON-LD.
    """
    if not config["zakres_dat"]["odsiej_po_lastmod"]:
        return True
    if not entry.lastmod:
        return True
    return entry.lastmod >= config["zakres_dat"]["od"]


# --------------------------------------------------------------------------- #
# stage 3: parsing
# --------------------------------------------------------------------------- #


@dataclass
class Record:
    """One Demagog article, as far as it could be read off the page."""

    url: str
    slug: str
    part: str
    sitemap_file: str

    # One article can review several claims: 14% of fake-news pages carry more
    # than one ClaimReview block, up to eight. Each becomes its own record, and
    # the pair (url, claim_index) identifies it. Records sharing a url belong to
    # one independence group by the first rule of section 3.3.2.
    claim_index: int = 0
    claims_on_page: int = 1

    claim: str | None = None
    claim_source: str = "brak"          # claimreview | quote_block | brak

    verdict_raw: str | None = None      # wording as rendered on the page today
    # The portal renamed the "czesciowy falsz" taxonomy term, so statement pages
    # render the new name even on old articles. Free-text JSON-LD still carries
    # the wording used at publication, which section 3.3.1 requires be kept so
    # that the unification stays reversible.
    verdict_raw_jsonld: str | None = None
    verdict: str | None = None          # canonical key from config
    verdict_source: str = "brak"        # icon_slug | claimreview | brak
    verdict_mapped: str | None = None   # potwierdzone | obalone | wykluczone | None

    published_at: str | None = None
    justification: str | None = None
    justification_chars: int = 0
    summary_points: list[str] = field(default_factory=list)

    topics: list[str] = field(default_factory=list)
    topics_top_level: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)

    # How the claim reached manual review, or None when step one did not admit it:
    #   topic_tag       a topic tag pointed at one of the seven domains
    #   conspiracy_tag  admitted on the C3 marker alone, domain assigned by hand
    #   no_tags         the article carries no topic tag, so step one had nothing
    #                   to go on and refusing would be a call without evidence
    # Reported in section 3.3.1 and used in chapter four to check whether claims
    # admitted by the conspiracy route behave differently.
    admission_route: str | None = None

    sources: list[str] = field(default_factory=list)        # cited in the justification
    claim_appearances: list[str] = field(default_factory=list)  # where the claim was made

    speaker: str | None = None
    has_claimreview: bool = False
    rejected: str | None = None         # reason, when the record is unusable


def _json_ld_nodes(soup: BeautifulSoup, wanted: str) -> list[dict[str, Any]]:
    """Collects every JSON-LD node of a given @type, at any nesting depth."""
    found: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("@type") == wanted:
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for tag in soup.find_all("script", type="application/ld+json"):
        if not tag.string:
            continue
        try:
            walk(json.loads(tag.string))
        except json.JSONDecodeError:
            continue
    return found


def _normalise(text: str) -> str:
    """Casefolds and strips diacritics so verdict variants compare equal."""
    stripped = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))
    return " ".join(stripped.lower().split())


def build_verdict_lookup(config: dict[str, Any]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, variants in config["werdykty"]["warianty"].items():
        for variant in variants:
            lookup[_normalise(variant)] = canonical
    return lookup


def normalise_verdict(raw: str, lookup: dict[str, str]) -> str | None:
    """Maps free-text rating wording onto a canonical verdict key.

    reviewRating.alternateName is not a clean label: it is often the verdict glued
    to the first sentence of the justification ("Fałsz. Cytat jest zmyślony."),
    and occasionally carries no label at all. Everything up to the first full stop
    is tried first, then the whole string. Anything that does not match the closed
    vocabulary is left unrecognised for manual review rather than guessed at.
    """
    candidates = [raw.split(".")[0], raw]
    for candidate in candidates:
        key = _normalise(candidate).rstrip(" .,:;")
        if key in lookup:
            return lookup[key]
    return None


def _text_of(node: Any) -> str:
    return " ".join(node.get_text(" ", strip=True).split())


def _justification_node(soup: BeautifulSoup):
    """Returns the article body.

    `.dg-post-content__inner` occurs twice on the page and the first one is empty,
    so the node with the most text is the real body.
    """
    candidates = soup.select(".dg-post-content__inner")
    if not candidates:
        return None
    return max(candidates, key=lambda n: len(n.get_text(strip=True)))


def parse_article(
    html: str,
    entry: ArchiveEntry,
    config: dict[str, Any],
    verdict_lookup: dict[str, str],
    topic_parents: dict[str, str],
) -> list[Record]:
    """Reads one archive page into one record per reviewed claim.

    Most pages review a single claim, but 14 percent of fake-news analyses carry
    several ClaimReview blocks, each with its own claim and verdict, so the page
    yields several records. A page with no ClaimReview still yields one record,
    filled in from the rendered markup, and carries its own rejection reason when
    nothing usable could be read.
    """
    soup = BeautifulSoup(html, "lxml")
    claim_reviews = _json_ld_nodes(soup, "ClaimReview")
    web_pages = _json_ld_nodes(soup, "WebPage")

    # --- page-level fields, shared by every claim on the page --------------- #
    published_at: str | None = None
    if web_pages and web_pages[0].get("datePublished"):
        published_at = web_pages[0]["datePublished"][:10]
    elif claim_reviews and claim_reviews[0].get("datePublished"):
        published_at = claim_reviews[0]["datePublished"][:10]

    # Strip scripts before touching the rendered markup.
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    page_appearances: list[str] = []
    quote_source = soup.select_one(".dg-post-quote__source a")
    if quote_source and quote_source.get("href"):
        page_appearances.append(quote_source["href"])

    person = soup.select_one(".dg-post-person__desc h4")
    page_speaker = _text_of(person) if person else None

    quote = soup.select_one(".dg-post-quote__statement p")
    page_claim = _text_of(quote) if quote is not None else None

    # Statements carry a verdict badge whose icon filename is a stable machine key
    # (verified unchanged from 2014 to 2026). Fake-news analyses have no verdict
    # field in the CMS at all, so free text from JSON-LD is the only path there.
    badge_verdict: str | None = None
    badge_raw: str | None = None
    evaluation = soup.select_one(".dg-post-quote__evaluation")
    if evaluation is not None:
        image = evaluation.find("img")
        match = ICON_SLUG.search(image.get("src", "") if image else "")
        if match:
            slug = match.group(1).replace("-", "_")
            if slug in config["werdykty"]["mapowanie"]:
                badge_verdict = slug
        # `> p` and not a descendant: the block also holds the methodology tooltip.
        label = evaluation.find("p", recursive=False)
        if label:
            badge_raw = _text_of(label)

    summary_points: list[str] = []
    sources: list[str] = []
    justification: str | None = None
    body = _justification_node(soup)
    if body is not None:
        summary = body.select_one(".summary-text")
        if summary:
            summary_points = [_text_of(li) for li in summary.select("li")]

        boilerplate = set(config["parsowanie"]["hosty_boilerplate"])
        seen_sources: set[str] = set()
        for anchor in body.select('a[data-wpel-link="external"]'):
            href = (anchor.get("href") or "").strip()
            if not href.startswith("http"):
                continue
            host = urlparse(href).netloc.removeprefix("www.")
            if host in boilerplate or href in seen_sources:
                continue
            seen_sources.add(href)
            sources.append(href)

        justification = _text_of(body)

    topics: list[str] = []
    topics_top_level: list[str] = []
    domains: list[str] = []
    category_to_domains = config["kategoria_do_domen"]
    # The --desktop variant and not --mobile: on fake-news pages the mobile block
    # is truncated to the first two tags, while the desktop one carries them all.
    for anchor in soup.select(".dg-post-content__tags--desktop a"):
        href = anchor.get("href") or ""
        if "/tematy/" not in href:
            continue
        slug = href.split("/tematy/")[1].strip("/").split("/")[-1]
        if not slug or slug in topics:
            continue
        topics.append(slug)
        # Tags arrive as flat leaf slugs, while the table lists only parents, so
        # every tag is normalised to its top-level parent before the lookup.
        parent = topic_parents.get(slug, slug)
        if parent not in topics_top_level:
            topics_top_level.append(parent)
        for domain in category_to_domains.get(parent, []):
            if domain not in domains:
                domains.append(domain)

    def blank(index: int, total: int) -> Record:
        return Record(
            url=entry.url,
            slug=entry.slug,
            part=entry.part_from_url,
            sitemap_file=entry.sitemap_file,
            claim_index=index,
            claims_on_page=total,
            published_at=published_at,
            justification=justification,
            justification_chars=len(justification or ""),
            summary_points=list(summary_points),
            topics=list(topics),
            topics_top_level=list(topics_top_level),
            domains=list(domains),
            sources=list(sources),
            has_claimreview=bool(claim_reviews),
        )

    records: list[Record] = []
    total = len(claim_reviews) or 1

    for index, review in enumerate(claim_reviews):
        record = blank(index, total)

        claimed = review.get("claimReviewed")
        if isinstance(claimed, str) and claimed.strip():
            record.claim = " ".join(claimed.split())
            record.claim_source = "claimreview"

        item = review.get("itemReviewed") or {}
        author = item.get("author") or {}
        if isinstance(author, dict) and author.get("name"):
            record.speaker = author["name"]
        record.claim_appearances = list(page_appearances)
        for appearance in item.get("appearance") or []:
            if isinstance(appearance, dict) and appearance.get("url"):
                # Trailing %20 shows up in these URLs.
                url = appearance["url"].strip().rstrip("%20")
                if url not in record.claim_appearances:
                    record.claim_appearances.append(url)

        raw = (review.get("reviewRating") or {}).get("alternateName")
        if isinstance(raw, str) and raw.strip():
            record.verdict_raw_jsonld = " ".join(raw.split())

        # The badge describes the page as a whole, so it only speaks for a page
        # that reviews exactly one claim.
        if total == 1 and badge_verdict:
            record.verdict = badge_verdict
            record.verdict_source = "icon_slug"
            record.verdict_raw = badge_raw
        elif record.verdict_raw_jsonld:
            record.verdict = normalise_verdict(record.verdict_raw_jsonld, verdict_lookup)
            record.verdict_source = "claimreview" if record.verdict else "brak"
            record.verdict_raw = record.verdict_raw_jsonld

        if record.claim is None and total == 1 and page_claim:
            record.claim = page_claim
            record.claim_source = "quote_block"
        if record.speaker is None:
            record.speaker = page_speaker
        records.append(record)

    if not records:
        # No ClaimReview at all: everything has to come from the markup.
        record = blank(0, 1)
        record.claim = page_claim
        record.claim_source = "quote_block" if page_claim else "brak"
        record.claim_appearances = list(page_appearances)
        record.speaker = page_speaker
        record.verdict = badge_verdict
        record.verdict_raw = badge_raw
        record.verdict_source = "icon_slug" if badge_verdict else "brak"
        records.append(record)

    for record in records:
        if record.verdict:
            record.verdict_mapped = config["werdykty"]["mapowanie"].get(record.verdict)
        record.rejected = _rejection_reason(record, config)
        if record.rejected is None:
            record.admission_route = _admission_route(record, config)

    return records


def _admission_route(record: Record, config: dict[str, Any]) -> str | None:
    """Says how step one admitted the claim, or None when it did not.

    A topic tag pointing at a domain is the primary route. Beyond it, the
    conspiracy-theory tag admits on the strength of the C3 signal alone, and an
    article with no topic tag at all is admitted because refusing it would be a
    decision taken with no evidence either way. Both extra routes hand the domain
    question to manual review rather than answering it here.
    """
    step_one = config.get("krok_pierwszy") or {}
    if record.verdict == "nieweryfikowalne":
        return None
    if record.domains:
        return "topic_tag"
    if set(record.topics) & set(step_one.get("slugi_wpuszczajace") or []):
        return "conspiracy_tag"
    if not record.topics and step_one.get("wpuszczaj_bez_tagow"):
        return "no_tags"
    return None


def _rejection_reason(record: Record, config: dict[str, Any]) -> str | None:
    """Names why a record cannot be used, most specific reason first."""
    # Decided on the claim alone. Applying it to the verdict text as well threw
    # out a Polish record whose justification quoted a Belarusian name in
    # Cyrillic: a foreign quotation inside Polish prose says nothing about the
    # language of the claim being verified.
    if config["parsowanie"]["odrzuc_obce_jezyki"] and not claim_is_polish(record.claim or ""):
        # Named separately so it never gets confused with a dictionary miss.
        return "jezyk_inny_niz_polski"
    if record.published_at is None:
        return "brak_daty_publikacji"
    if not (config["zakres_dat"]["od"] <= record.published_at <= config["zakres_dat"]["do"]):
        return "poza_zakresem_dat"
    if record.claim is None:
        return "brak_twierdzenia"
    if record.verdict is None:
        return "werdykt_nierozpoznany" if record.verdict_raw else "brak_werdyktu"
    return None


# --------------------------------------------------------------------------- #
# stage plumbing
# --------------------------------------------------------------------------- #


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_entries(path: Path = URLS_PATH) -> Iterator[ArchiveEntry]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield ArchiveEntry(**json.loads(line))


def cmd_enumerate(config: dict[str, Any]) -> None:
    fetcher = fetcher_from_config(config)
    entries = enumerate_archive(fetcher, config)

    mismatched = [e for e in entries if not e.part_agrees]
    if mismatched:
        raise SystemExit(
            f"Segment adresu nie zgadza sie z rodzina mapy strony dla {len(mismatched)} "
            f"opracowan, np. {mismatched[0].url}"
        )

    topics = build_topic_parents(fetcher, config["zrodlo"]["host"])
    TOPICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOPICS_PATH.write_text(json.dumps(topics, ensure_ascii=False, indent=2), encoding="utf-8")

    write_jsonl(URLS_PATH, [asdict(e) for e in entries])

    kept = [e for e in entries if keep_for_download(e, config)]
    by_part = {p: sum(1 for e in entries if e.part_from_url == p) for p in PARTS}
    print(f"enumeracja z dnia {date.today().isoformat()}")
    print(f"  opracowan w mapach strony : {len(entries)}  {by_part}")
    print(f"  segment zgodny z mapa     : {len(entries) - len(mismatched)}/{len(entries)}")
    print(f"  po odsianiu po lastmod    : {len(kept)}")
    print(f"  kategorii w taksonomii    : {len(topics)}")
    print(f"  zapisano                  : {URLS_PATH}")
    # Deliberately not compared against today's date. The cutoff is frozen: the
    # funnel counts are a table in section 3.3.1, so a moving boundary would mean
    # the table stops reproducing from one day to the next. A warning here would
    # only invite someone to "fix" the constant.
    print(f"  data zamkniecia zbioru    : {config['zakres_dat']['do']} (zamrozona)")


def cmd_fetch(config: dict[str, Any], limit: int | None) -> None:
    fetcher = fetcher_from_config(config)
    entries = [e for e in read_entries() if keep_for_download(e, config)]
    todo = [e for e in entries if not fetcher.is_cached(e.url)]
    if limit is not None:
        todo = todo[:limit]

    print(f"do pobrania: {len(todo)} z {len(entries)} (reszta w pamieci podrecznej)")
    for index, entry in enumerate(todo, 1):
        try:
            fetcher.fetch(entry.url)
        except Exception as exc:  # noqa: BLE001 - one bad page must not stop the run
            print(f"  !! {type(exc).__name__}: {entry.url}")
        if index % 100 == 0:
            print(f"  {index}/{len(todo)}")
    print("gotowe:", fetcher.stats())


def cmd_parse(config: dict[str, Any]) -> None:
    fetcher = fetcher_from_config(config)
    verdict_lookup = build_verdict_lookup(config)
    topic_parents = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))

    records: list[Record] = []
    pages = 0
    for entry in read_entries():
        html = fetcher.read(entry.url)
        if html is None:
            continue
        pages += 1
        records.extend(parse_article(html, entry, config, verdict_lookup, topic_parents))

    write_jsonl(RECORDS_PATH, [asdict(r) for r in records])
    print_funnel(records, pages, config)
    print(f"\nzapisano {RECORDS_PATH}")


def print_funnel(records: list[Record], pages: int, config: dict[str, Any]) -> None:
    """Prints the qualification funnel of section 3.3.1."""
    from collections import Counter

    # Counted from the date itself, not from the absence of that rejection reason:
    # a record refused earlier in the chain (say, for language) never carries the
    # date reason and would otherwise be counted as in range whatever its date.
    since, until = config["zakres_dat"]["od"], config["zakres_dat"]["do"]
    in_range = [r for r in records if r.published_at and since <= r.published_at <= until]
    readable = [r for r in in_range if r.rejected is None]
    admitted = [r for r in readable if r.admission_route]

    print("=" * 66)
    print("LEJEK KWALIFIKACJI, KROK PIERWSZY")
    print("=" * 66)
    print(f"  opracowan pobranych i sparsowanych   : {pages:6}")
    print(f"  twierdzen wyekstrahowanych           : {len(records):6}")
    print(f"  twierdzen w zakresie dat             : {len(in_range):6}")
    print(f"  twierdzen odczytanych bez odrzucenia : {len(readable):6}")
    print(f"  PO KROKU PIERWSZYM                   : {len(admitted):6}")

    print("\n  drogi wejscia:")
    routes = Counter(r.admission_route for r in admitted)
    for route in ("topic_tag", "conspiracy_tag", "no_tags"):
        count = routes.get(route, 0)
        share = count / len(admitted) if admitted else 0
        print(f"     {route:16} {count:6}  {share:6.1%}")

    print("\n  przyczyny odrzucenia przy odczycie:")
    for reason, count in Counter(r.rejected for r in in_range if r.rejected).most_common():
        print(f"     {reason:40} {count:6}")

    print("\n  wg czesci archiwum (po kroku pierwszym):")
    for part, count in Counter(r.part for r in admitted).most_common():
        print(f"     {part:16} {count:6}")

    print("\n  domeny kandydujace (rekord moze miec kilka):")
    for domain, count in Counter(d for r in admitted for d in r.domains).most_common():
        print(f"     {domain:26} {count:6}")

    print("\n  werdykt odwzorowany (tabela 2.1):")
    for mapped, count in Counter(r.verdict_mapped for r in admitted).most_common():
        print(f"     {str(mapped):16} {count:6}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["enumerate", "fetch", "parse"])
    parser.add_argument("--config", default="config/demagog.yaml")
    parser.add_argument("--limit", type=int, default=None, help="tylko dla stage=fetch")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.stage == "enumerate":
        cmd_enumerate(config)
    elif args.stage == "fetch":
        cmd_fetch(config, args.limit)
    else:
        cmd_parse(config)


if __name__ == "__main__":
    main()
