"""Polish Wikipedia as the contextual layer of the reference corpus (spec 3.2.1).

Four stages, each resumable by re-running it, each reading the dump from disk
and never from the network::

    python -m src.corpus.wikipedia index      # dump -> category graph + page index
    python -m src.corpus.wikipedia nasiona    # seed reconnaissance, no extraction
    python -m src.corpus.wikipedia select     # category traversal -> candidates
    python -m src.corpus.wikipedia extract    # wikitext -> documents

Selection follows section 3.2.1 in two stages. First, four to seven seed
categories per domain, walked down the category tree to the third level, with
housekeeping categories skipped. Second, the candidate set is narrowed by a
keyword list for the domain, tested against the title and the first paragraph.

The depth limit is what the thesis argues for; the article ceilings are a guard
rail on top of it, because the category graph is cyclic and has edges leading
out of the domain. A ceiling that fires is reported, never applied silently.
"""

from __future__ import annotations

import argparse
import bz2
import json
import re
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml
from lxml import etree

from src.common.dokument import (
    ContractError,
    Document,
    content_hash,
    document_id,
    iso_day,
    normalise_text,
    validate,
)
from src.corpus.wikipedia_dump import CONFIG_PATH, dump_path, load_config

OUT_DIR = Path("data/corpus")
CATEGORIES_PATH = OUT_DIR / "wikipedia_categories.jsonl"
PAGES_PATH = OUT_DIR / "wikipedia_pages.jsonl"
CANDIDATES_PATH = OUT_DIR / "wikipedia_candidates.jsonl"
DOCUMENTS_PATH = OUT_DIR / "wikipedia_documents.jsonl"
PROBLEMS_PATH = OUT_DIR / "wikipedia_problemy.jsonl"

# Category links in the wikitext. Both the Polish name and the English alias
# work on plwiki, and the sort key after the pipe is not part of the name.
CATEGORY_LINK = re.compile(r"\[\[\s*(?:Kategoria|Category)\s*:\s*([^\]|#]+)", re.IGNORECASE)

# Media links, which carry captions that would otherwise land in the text.
MEDIA_PREFIX = re.compile(r"^\s*(?:Plik|File|Grafika|Image|Media)\s*:", re.IGNORECASE)

DISAMBIGUATION_TEMPLATE = re.compile(r"\{\{\s*(?:ujednoznacznienie|disambig)", re.IGNORECASE)
DISAMBIGUATION_CATEGORY = re.compile(r"ujednoznaczni", re.IGNORECASE)

HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)


def normalise_title(title: str) -> str:
    """MediaWiki treats underscores as spaces and upper-cases the first letter."""
    title = title.replace("_", " ").strip()
    return title[:1].upper() + title[1:] if title else title


# A category page is titled "Kategoria:Ekologia", but the links to it inside
# other pages name it "Ekologia". Both sides have to be reduced to the same
# form, or every edge of the graph points at a name that exists nowhere.
CATEGORY_PREFIX = re.compile(r"^(?:Kategoria|Category)\s*:\s*", re.IGNORECASE)


def category_name(title: str) -> str:
    return normalise_title(CATEGORY_PREFIX.sub("", title))


# --------------------------------------------------------------------------- #
# stage 1: one streaming pass over the dump
# --------------------------------------------------------------------------- #


def _export_namespace(path: Path) -> str:
    """Read the export schema version off the dump header.

    The version moves between dumps (0.10, 0.11, ...) and hard-coding it would
    make the parser fail silently on the next dump rather than loudly now.
    """
    with bz2.open(path, "rt", encoding="utf-8") as stream:
        head = stream.read(4096)
    match = re.search(r'xmlns="([^"]+)"', head)
    if not match:
        raise RuntimeError(f"nie znaleziono przestrzeni nazw eksportu w {path}")
    return match.group(1)


@dataclass
class Page:
    title: str
    namespace: int
    is_redirect: bool
    text: str
    # Identity of the frozen version, required by docs/format_dokumentu.md.
    # page_id survives a rename of the article; revision_id and its timestamp
    # identify the one version the dump froze. The timestamp is what becomes
    # published_at: the dump date is common to every article and would say
    # nothing about how old a given text is.
    page_id: str = ""
    revision_id: str = ""
    revision_timestamp: str = ""


def iter_pages(path: Path) -> Iterator[Page]:
    """Yield every page of the dump, holding one page in memory at a time."""
    namespace = _export_namespace(path)
    tag = f"{{{namespace}}}page"

    def child(element: Any, name: str) -> Any:
        return element.find(f"{{{namespace}}}{name}")

    with bz2.open(path, "rb") as stream:
        context = etree.iterparse(stream, events=("end",), tag=tag)
        for _, element in context:
            revision = child(element, "revision")
            text_node = child(revision, "text") if revision is not None else None

            def value(node: Any, name: str) -> str:
                found = child(node, name) if node is not None else None
                return (found.text or "") if found is not None else ""

            yield Page(
                title=(child(element, "title").text or ""),
                namespace=int(child(element, "ns").text or 0),
                is_redirect=child(element, "redirect") is not None,
                text=(text_node.text or "") if text_node is not None else "",
                # find() returns the first matching direct child, so the page id
                # here and the revision id below do not collide despite the
                # shared tag name.
                page_id=value(element, "id"),
                revision_id=value(revision, "id"),
                revision_timestamp=value(revision, "timestamp"),
            )
            # Free the finished page and the siblings the parser keeps behind
            # it; without this the whole 12 GB tree accumulates in memory.
            element.clear()
            parent = element.getparent()
            if parent is not None:
                while element.getprevious() is not None:
                    del parent[0]


def page_categories(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for name in CATEGORY_LINK.findall(text):
        seen.setdefault(normalise_title(name), None)
    return list(seen)


def cmd_index(config: dict[str, Any]) -> None:
    """Split the dump into a category graph and an article index.

    Both come out of the same pass. Article text is not stored here: keeping the
    body of 1.6 million articles would cost tens of gigabytes to serve a
    selection that touches a few percent of them. The extraction stage makes a
    second pass and reads the text only for the candidates.
    """
    spec = config["ekstrakcja"]
    article_ns = int(spec["przestrzen_artykulow"])
    category_ns = int(spec["przestrzen_kategorii"])
    path = dump_path(config)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(int)

    with CATEGORIES_PATH.open("w", encoding="utf-8") as categories, \
            PAGES_PATH.open("w", encoding="utf-8") as pages:
        for page in iter_pages(path):
            counts["stron"] += 1
            if page.namespace == category_ns:
                counts["kategorii"] += 1
                if page.is_redirect:
                    counts["kategorii_przekierowan"] += 1
                    continue
                categories.write(json.dumps({
                    "tytul": category_name(page.title),
                    "rodzice": page_categories(page.text),
                }, ensure_ascii=False) + "\n")
            elif page.namespace == article_ns:
                counts["artykulow"] += 1
                if page.is_redirect:
                    counts["przekierowan"] += 1
                    continue
                own = page_categories(page.text)
                disambiguation = bool(DISAMBIGUATION_TEMPLATE.search(page.text)) or any(
                    DISAMBIGUATION_CATEGORY.search(name) for name in own
                )
                if disambiguation:
                    counts["ujednoznaczniajacych"] += 1
                pages.write(json.dumps({
                    "tytul": normalise_title(page.title),
                    "kategorie": own,
                    "ujednoznaczniajaca": disambiguation,
                }, ensure_ascii=False) + "\n")
            if counts["stron"] % 200_000 == 0:
                print(f"  {counts['stron']:>9} stron, {counts['artykulow']:>8} artykulow")

    for key, value in counts.items():
        print(f"  {key:24} {value:>9}")


# --------------------------------------------------------------------------- #
# stage 2: category traversal
# --------------------------------------------------------------------------- #


def load_seeds(config: dict[str, Any]) -> dict[str, Any]:
    return yaml.safe_load(Path(config["plik_kategorii"]).read_text(encoding="utf-8"))


def housekeeping_pattern(patterns: list[str]) -> re.Pattern[str]:
    """Compile the housekeeping list into one whole-word pattern.

    Whole words, not substrings: `listy` sits inside `balistyka`, and matching
    it as a substring would drop the whole ballistics branch from the security
    domain as if it were a maintenance category.
    """
    words = "|".join(re.escape(fold(pattern)) for pattern in patterns)
    return re.compile(rf"\b(?:{words})\b")


def is_housekeeping(name: str, patterns: list[str] | re.Pattern[str]) -> bool:
    """Categories that group pages by maintenance status, not by subject.

    Section 3.2.1 excludes them because they cut across the whole encyclopaedia:
    one such edge inside the walk pulls in articles from every domain at once.
    """
    if isinstance(patterns, list):
        patterns = housekeeping_pattern(patterns)
    return bool(patterns.search(fold(name)))


@dataclass
class Graph:
    children: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    articles: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    known: set[str] = field(default_factory=set)


def load_graph() -> Graph:
    """Invert the stored parent links into a child lookup, once."""
    graph = Graph()
    with CATEGORIES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            # Applied again on read so an index written before the prefix was
            # stripped at the source still loads into a connected graph.
            name = category_name(row["tytul"])
            graph.known.add(name)
            for parent in row["rodzice"]:
                graph.children[category_name(parent)].append(name)
    with PAGES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["ujednoznaczniajaca"]:
                continue
            for category in row["kategorie"]:
                graph.articles[category_name(category)].append(row["tytul"])
    return graph


def walk(
    graph: Graph,
    seed: str,
    depth: int,
    patterns: list[str] | re.Pattern[str],
    category_ceiling: int,
    article_ceiling: int,
) -> tuple[list[str], set[str], list[str]]:
    """Breadth-first walk of the category tree below one seed.

    Returns the categories visited, the articles found and the reasons a ceiling
    stopped the walk. Breadth-first order matters: when a ceiling does fire, what
    survives is the material closest to the seed, which is the material most
    likely to belong to the domain.

    The visited set also breaks the cycles: the category graph is not a tree, and
    a plain recursion down it does not terminate.
    """
    # Compiled once here rather than per child: the walk tests tens of
    # thousands of category names.
    if isinstance(patterns, list):
        patterns = housekeeping_pattern(patterns)

    visited: set[str] = {seed}
    articles: set[str] = set()
    order: list[str] = []
    warnings: list[str] = []
    queue: deque[tuple[str, int]] = deque([(seed, 0)])

    while queue:
        category, level = queue.popleft()
        order.append(category)
        articles.update(graph.articles.get(category, ()))

        if len(articles) >= article_ceiling:
            warnings.append(f"sufit artykulow {article_ceiling} osiagniety na poziomie {level}")
            break
        if level >= depth:
            continue

        for child in graph.children.get(category, ()):
            if child in visited or is_housekeeping(child, patterns):
                continue
            if len(visited) >= category_ceiling:
                warnings.append(f"sufit kategorii {category_ceiling} osiagniety na poziomie {level}")
                queue.clear()
                break
            visited.add(child)
            queue.append((child, level + 1))

    return order, articles, warnings


def cmd_nasiona(config: dict[str, Any]) -> None:
    """Reconnaissance for the seed list: does it exist, and how much does it pull.

    Run before the seed table is approved. It reads the category graph only and
    extracts no text, so it answers "is this list the right one" without
    committing to it.
    """
    seeds = load_seeds(config)
    settings = config["kategorie"]
    patterns = settings["porzadkowe_wzorce"]
    graph = load_graph()

    depth = int(settings["glebokosc"])
    # No ceiling during reconnaissance: the point is to see how large the walk
    # really gets, which a ceiling would hide behind its own limit.
    unlimited = 10**9

    total: set[str] = set()
    missing: list[str] = []
    print(f"{'poz. 1':>8}{'poz. 2':>8}{'poz. 3':>8}{'wlasne':>8}{'kat.':>7}  kategoria nasienna")

    for domain, spec in seeds["domeny"].items():
        print(f"\n{spec['nazwa']}")
        per_seed: dict[str, set[str]] = {}
        rows: list[tuple[str, list[int], int]] = []

        for seed in spec["kategorie_nasienne"]:
            seed = category_name(seed)
            if seed not in graph.known:
                missing.append(seed)
                print(f"{'BRAK':>8}{'':>31}  {seed}   <- nie ma takiej kategorii w zrzucie")
                continue
            sizes = []
            for level in range(1, depth + 1):
                order, articles, _ = walk(graph, seed, level, patterns, unlimited, unlimited)
                sizes.append(len(articles))
            per_seed[seed] = articles
            rows.append((seed, sizes, len(order)))

        domain_articles: set[str] = set()
        for articles in per_seed.values():
            domain_articles |= articles

        for seed, sizes, categories in rows:
            # What this seed brings that no other seed of the same domain does.
            # A seed whose own contribution is zero is carried by its siblings
            # and only costs walking time.
            others: set[str] = set()
            for other, articles in per_seed.items():
                if other != seed:
                    others |= articles
            own = len(per_seed[seed] - others)
            print("".join(f"{n:>8}" for n in sizes)
                  + f"{own:>8}{categories:>7}  {seed}")

        print(f"{len(domain_articles):>31}  RAZEM w domenie, bez powtorzen")
        total |= domain_articles

    print(f"\n  kandydatow lacznie, bez powtorzen: {len(total)}")
    print("  (przed zawezeniem slowami kluczowymi)")
    if missing:
        print(f"  UWAGA: nieistniejace kategorie nasienne: {missing}")


def cmd_select(config: dict[str, Any]) -> None:
    seeds = load_seeds(config)
    settings = config["kategorie"]
    patterns = settings["porzadkowe_wzorce"]
    graph = load_graph()

    assignment: dict[str, dict[str, Any]] = {}
    for domain, spec in seeds["domeny"].items():
        for seed in spec["kategorie_nasienne"]:
            seed = category_name(seed)
            if seed not in graph.known:
                print(f"  UWAGA: kategoria nasienna nie istnieje: {seed}")
                continue
            _, articles, warnings = walk(
                graph, seed, settings["glebokosc"], patterns,
                settings["sufit_kategorii_na_nasienie"],
                settings["sufit_artykulow_na_nasienie"],
            )
            for warning in warnings:
                print(f"  UWAGA: {seed}: {warning}")
            for title in articles:
                row = assignment.setdefault(title, {"tytul": title, "domeny": [], "nasiona": []})
                if domain not in row["domeny"]:
                    row["domeny"].append(domain)
                if seed not in row["nasiona"]:
                    row["nasiona"].append(seed)

    if len(assignment) > settings["sufit_artykulow_lacznie"]:
        print(f"  UWAGA: kandydatow {len(assignment)}, sufit laczny "
              f"{settings['sufit_artykulow_lacznie']} przekroczony")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CANDIDATES_PATH.open("w", encoding="utf-8") as handle:
        for row in sorted(assignment.values(), key=lambda r: r["tytul"]):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  kandydatow: {len(assignment)} -> {CANDIDATES_PATH}")


# --------------------------------------------------------------------------- #
# stage 3: wikitext -> text
# --------------------------------------------------------------------------- #


def strip_nested(text: str, opening: str, closing: str) -> str:
    """Remove balanced {{...}} or {|...|} spans, including nested ones.

    Written as a scanner rather than a regular expression because templates
    nest, and a regular expression either stops at the first closing brace or
    swallows everything to the last one.
    """
    out: list[str] = []
    depth = 0
    index = 0
    length = len(text)
    while index < length:
        if text.startswith(opening, index):
            depth += 1
            index += len(opening)
        elif depth and text.startswith(closing, index):
            depth -= 1
            index += len(closing)
        else:
            if not depth:
                out.append(text[index])
            index += 1
    return "".join(out)


def strip_links(text: str) -> str:
    """Resolve wiki links to their display text, dropping media and categories."""
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text.startswith("[[", index):
            depth = 1
            cursor = index + 2
            while cursor < length and depth:
                if text.startswith("[[", cursor):
                    depth += 1
                    cursor += 2
                elif text.startswith("]]", cursor):
                    depth -= 1
                    cursor += 2
                else:
                    cursor += 1
            inner = text[index + 2:cursor - 2]
            if MEDIA_PREFIX.match(inner) or CATEGORY_LINK.match("[[" + inner):
                pass  # a picture caption or a category link, not running text
            else:
                out.append(strip_links(inner.split("|")[-1]))
            index = cursor
        else:
            out.append(text[index])
            index += 1
    return "".join(out)


def clean_wikitext(text: str, drop_sections: list[str]) -> tuple[str, list[dict[str, Any]]]:
    """Wikitext to plain text, keeping section headings (spec 3.2.1).

    Removed: templates, tables, footnotes, comments, media captions and the
    sections listed in the configuration, which hold bibliography and link
    lists rather than substantive content.
    """
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL | re.IGNORECASE)
    for tag in ("gallery", "table", "math", "score", "timeline", "imagemap", "syntaxhighlight"):
        text = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = strip_nested(text, "{|", "|}")
    text = strip_nested(text, "{{", "}}")
    text = strip_links(text)
    text = re.sub(r"\[(?:https?|//)\S+?(?:\s+([^\]]*))?\]", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("&nbsp;", " ").replace("&ndash;", "-").replace("&amp;", "&")
    text = re.sub(r"'{2,}", "", text)

    sections: list[dict[str, Any]] = []
    current = {"naglowek": None, "wiersze": []}
    dropped = {fold(name) for name in drop_sections}
    skipping = False

    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            if current["wiersze"]:
                sections.append(current)
            title = heading.group(2).strip()
            skipping = fold(title) in dropped
            current = {"naglowek": title, "wiersze": []}
            continue
        if skipping:
            continue
        line = line.strip()
        if not line or line.startswith(("|", "!", "{", "}")):
            continue
        line = re.sub(r"^[*#:;]+\s*", "", line)
        if line:
            current["wiersze"].append(line)
    if current["wiersze"]:
        sections.append(current)

    parts: list[str] = []
    for section in sections:
        if section["naglowek"]:
            parts.append(section["naglowek"])
        parts.append("\n".join(section["wiersze"]))
    body = "\n\n".join(part for part in parts if part).strip()
    sections = [
        {"naglowek": s["naglowek"], "znakow": sum(len(w) for w in s["wiersze"])}
        for s in sections
    ]
    return body, sections


def first_paragraph(body: str) -> str:
    for block in body.split("\n\n"):
        block = block.strip()
        if len(block) > 80:
            return block
    return body[:1000]


def fold(text: str) -> str:
    """Lower-case and drop Polish diacritics from both sides of a comparison.

    Folding makes a keyword written as `smiertelnosc` match `śmiertelność`, so a
    missing diacritic in the configuration cannot silently empty a keyword. The
    stroked l has no combining form and needs its own replacement.
    """
    text = unicodedata.normalize("NFKD", text.lower()).replace("ł", "l")
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def keyword_pattern(keywords: list[str]) -> re.Pattern[str]:
    """Compile the keyword list into one word-initial pattern.

    Matching is anchored at a word boundary so that a keyword may be written as
    a stem: `szczepion` catches szczepionka and szczepionkowy. A plain substring
    test would not do, because Polish stems collide inside longer words -- `lek`
    sits inside `elektryczność` -- and every such collision admits an article
    from outside the domain.
    """
    stems = "|".join(re.escape(fold(keyword)) for keyword in keywords)
    return re.compile(rf"\b(?:{stems})")


def matches_keywords(title: str, opening: str, pattern: re.Pattern[str]) -> bool:
    """Section 3.2.1: keywords tested against the title and the first paragraph."""
    return bool(pattern.search(fold(f"{title}\n{opening}")))


def admits(
    title: str,
    opening: str,
    body: str,
    pattern: re.Pattern[str],
    where: str,
    minimum: int,
) -> bool:
    """Stage two under the configured reading of the keyword rule.

    `pierwszy_akapit` is the wording of section 3.2.1. `caly_tekst` replaces it
    with a frequency test over the whole article, and `suma` admits an article
    that passes either. The three are not nested: an article whose lead mentions
    a keyword once passes the paragraph test and fails a threshold of two, so
    replacing one reading with the other loses material as well as gaining it.
    Anything but `pierwszy_akapit` departs from section 3.2.1 and belongs in
    docs/decyzje.md.
    """
    by_opening = matches_keywords(title, opening, pattern)
    if where == "pierwszy_akapit":
        return by_opening
    by_body = keyword_hits(title, body, pattern) >= minimum
    if where == "caly_tekst":
        return by_body
    if where == "suma":
        return by_opening or by_body
    raise ValueError(f"nieznany tryb dopasowania slow kluczowych: {where}")


def keyword_hits(title: str, body: str, pattern: re.Pattern[str]) -> int:
    """How many keyword occurrences the whole article carries.

    The wider variant of stage two. A single stray occurrence would let almost
    any long article through, so the caller applies a frequency threshold rather
    than testing for presence.
    """
    return len(pattern.findall(fold(f"{title}\n{body}")))


def dump_state(config: dict[str, Any]) -> dict[str, Any]:
    """The download manifest of the dump: its date, file name and checksum."""
    path = dump_path(config)
    state = path.with_suffix(path.suffix + ".state.json")
    return json.loads(state.read_text(encoding="utf-8"))


def build_document(
    page: Page,
    body: str,
    domains: list[str],
    state: dict[str, Any],
) -> Document:
    """One article as a corpus record (docs/format_dokumentu.md).

    published_at is the day of the revision the dump froze, never the dump date.
    A date shared by every article would carry no information, and the fragment
    header shown to the generator is supposed to say how old the content is.

    url points at the revision rather than at the article, because the article
    address moves on with every later edit while the record describes the one
    version that was indexed.
    """
    text = normalise_text(body)
    source_key = f"plwiki:{page.page_id}"
    version_key = page.revision_id
    return Document(
        id=document_id("wikipedia", source_key, version_key),
        url=f"https://pl.wikipedia.org/w/index.php?oldid={page.revision_id}",
        title=normalise_title(page.title),
        published_at=iso_day(page.revision_timestamp),
        fetched_at=state["pobrano"],
        source="wikipedia",
        domains=sorted(domains),
        source_type="wikitext",
        # A revision timestamp is when that version was published, not when a
        # page was touched: the dump freezes one revision and we describe it.
        date_kind="publikacja",
        content_hash=content_hash(text),
        text=text,
        provenance={
            "run_id": f"wikipedia-{state['data_zrzutu']}",
            "source_key": source_key,
            "version_key": version_key,
            "publication_date": {
                "method": "revision_timestamp",
                "source_ref": f"plwiki dump {state['data_zrzutu']}, page {page.page_id}, "
                              f"revision {page.revision_id}",
                "raw_value": page.revision_timestamp,
            },
            "page_id": page.page_id,
            "revision_id": page.revision_id,
            "revision_timestamp": page.revision_timestamp,
            "dump_date": state["data_zrzutu"],
            "dump_file": Path(state["plik"]).name,
            "dump_sha1": state["sha1"],
        },
    )


def cmd_extract(config: dict[str, Any]) -> None:
    seeds = load_seeds(config)
    spec = config["ekstrakcja"]
    keywords = {
        domain: keyword_pattern(d["slowa_kluczowe"])
        for domain, d in seeds["domeny"].items()
    }
    rule = config.get("slowa_kluczowe") or {}
    where = rule.get("gdzie", "pierwszy_akapit")
    minimum = int(rule.get("min_trafien", 3))
    state = dump_state(config)
    print(f"  regula slow kluczowych: {where}"
          + (f", prog {minimum}" if where != "pierwszy_akapit" else ""))

    candidates: dict[str, dict[str, Any]] = {}
    with CANDIDATES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            candidates[row["tytul"]] = row

    counts: dict[str, int] = defaultdict(int)
    counts["kandydatow"] = len(candidates)
    per_domain: dict[str, int] = defaultdict(int)
    problems: list[dict[str, Any]] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with DOCUMENTS_PATH.open("w", encoding="utf-8") as out:
        for page in iter_pages(dump_path(config)):
            if page.namespace != int(spec["przestrzen_artykulow"]):
                continue
            title = normalise_title(page.title)
            row = candidates.get(title)
            if row is None:
                continue
            counts["znalezionych_w_zrzucie"] += 1
            if page.is_redirect and spec["odrzuc_przekierowania"]:
                counts["przekierowan"] += 1
                continue
            body, _ = clean_wikitext(page.text, spec["usun_sekcje"])
            opening = first_paragraph(body)
            passing = [
                domain for domain in row["domeny"]
                if admits(title, opening, body, keywords[domain], where, minimum)
            ]
            if not passing:
                counts["odpadlo_na_slowach_kluczowych"] += 1
                continue
            if len(normalise_text(body)) < int(spec["min_znakow"]):
                counts["ponizej_progu_dlugosci"] += 1
                continue

            document = build_document(page, body, passing, state)
            try:
                validate(document)
            except ContractError as error:
                # A record that fails the contract is held out of the corpus and
                # registered, never repaired with a substitute value.
                counts["odrzucone_przez_kontrakt"] += 1
                problems.append({"tytul": title, "blad": str(error)})
                continue

            counts["zapisanych"] += 1
            for domain in passing:
                per_domain[domain] += 1
            out.write(json.dumps(document.to_json(), ensure_ascii=False) + "\n")

    counts["brak_strony_w_zrzucie"] = counts["kandydatow"] - counts["znalezionych_w_zrzucie"]
    print("\n  lejek ekstrakcji:")
    for key in ("kandydatow", "brak_strony_w_zrzucie", "przekierowan",
                "odpadlo_na_slowach_kluczowych", "ponizej_progu_dlugosci",
                "odrzucone_przez_kontrakt", "zapisanych"):
        print(f"     {key:32} {counts[key]:>8}")

    print("\n  dokumentow na domene (dokument moze nalezec do kilku):")
    for domain in seeds["domeny"]:
        print(f"     {domain:32} {per_domain[domain]:>8}")

    if problems:
        PROBLEMS_PATH.write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in problems),
            encoding="utf-8",
        )
        print(f"\n  UWAGA: {len(problems)} rekordow poza korpusem -> {PROBLEMS_PATH}")
    print(f"\n  {DOCUMENTS_PATH}")


def cmd_pomiar(config: dict[str, Any]) -> None:
    """Compare both readings of stage two before one of them is chosen.

    Section 3.2.1 tests the keywords against the title and the first paragraph.
    The wider reading tests the whole article and needs a frequency threshold,
    since one stray occurrence of a stem turns up in any long enough text. This
    command reports what each reading admits, per domain, so the choice is made
    on measured numbers rather than on an assumption about the wording.
    """
    seeds = load_seeds(config)
    spec = config["ekstrakcja"]
    patterns = {
        domain: keyword_pattern(d["slowa_kluczowe"])
        for domain, d in seeds["domeny"].items()
    }
    thresholds = (1, 2, 3, 5, 10)

    candidates: dict[str, list[str]] = {}
    with CANDIDATES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            candidates[row["tytul"]] = row["domeny"]

    opening_pass: dict[str, set[str]] = defaultdict(set)
    full_pass: dict[tuple[str, int], set[str]] = defaultdict(set)
    seen = 0

    for page in iter_pages(dump_path(config)):
        if page.namespace != int(spec["przestrzen_artykulow"]) or page.is_redirect:
            continue
        title = normalise_title(page.title)
        domains = candidates.get(title)
        if domains is None:
            continue
        seen += 1
        body, _ = clean_wikitext(page.text, spec["usun_sekcje"])
        if len(body) < int(spec["min_znakow"]):
            continue
        opening = first_paragraph(body)
        for domain in domains:
            if matches_keywords(title, opening, patterns[domain]):
                opening_pass[domain].add(title)
            hits = keyword_hits(title, body, patterns[domain])
            for threshold in thresholds:
                if hits >= threshold:
                    full_pass[(domain, threshold)].add(title)

    header = f"{'domena':32}{'akapit':>9}" + "".join(f"{'>=' + str(t):>9}" for t in thresholds)
    print(f"\n  kandydatow odczytanych ze zrzutu: {seen}\n")
    print("  " + header)
    every: dict[str, set[str]] = defaultdict(set)
    for domain in seeds["domeny"]:
        row = f"  {domain:32}{len(opening_pass[domain]):>9}"
        every["akapit"] |= opening_pass[domain]
        for threshold in thresholds:
            row += f"{len(full_pass[(domain, threshold)]):>9}"
            every[str(threshold)] |= full_pass[(domain, threshold)]
        print(row)
    print("  " + "-" * len(header))
    print(f"  {'RAZEM bez powtorzen':32}{len(every['akapit']):>9}"
          + "".join(f"{len(every[str(t)]):>9}" for t in thresholds))

    # The configured reading, which is the one the corpus is built with. Printed
    # per domain because these are the numbers that go into table 3.4.
    rule = config.get("slowa_kluczowe") or {}
    where = rule.get("gdzie", "pierwszy_akapit")
    minimum = int(rule.get("min_trafien", 3))
    chosen: dict[str, set[str]] = defaultdict(set)
    for domain in seeds["domeny"]:
        if where == "pierwszy_akapit":
            chosen[domain] = opening_pass[domain]
        elif where == "caly_tekst":
            chosen[domain] = full_pass[(domain, minimum)]
        else:
            chosen[domain] = opening_pass[domain] | full_pass[(domain, minimum)]

    union: set[str] = set()
    assigned = 0
    print(f"\n  ODCZYT WYBRANY: {where}, prog {minimum}\n")
    print(f"  {'domena':32}{'dokumentow':>12}")
    for domain, titles in chosen.items():
        print(f"  {domain:32}{len(titles):>12}")
        union |= titles
        assigned += len(titles)
    print("  " + "-" * 44)
    print(f"  {'suma kolumn (z powtorzeniami)':32}{assigned:>12}")
    print(f"  {'dokumentow unikalnych':32}{len(union):>12}")
    multi = assigned - len(union)
    print(f"  {'nadmiar wielodomenowy':32}{multi:>12}"
          f"   ({multi/len(union):.1%} wobec unikalnych)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etap", choices=["index", "nasiona", "select", "pomiar", "extract"])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    config = load_config(args.config)
    {"index": cmd_index, "nasiona": cmd_nasiona, "select": cmd_select,
     "pomiar": cmd_pomiar, "extract": cmd_extract}[args.etap](config)


if __name__ == "__main__":
    main()
