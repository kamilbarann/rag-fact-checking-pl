"""Offline tests for institutional discovery, cache resumption and parsing."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from src.corpus import gov


def config(tmp_path):
    settings = gov.example_config()
    settings["instytucje"]["gus"]["mapping_status"] = "approved"
    settings["output_dir"] = str(tmp_path / "corpus")
    settings["pobieranie"]["cache_root"] = str(tmp_path / "raw")
    settings["pobieranie"]["max_pages_per_institution"] = 2
    return settings


class FakeFetcher:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def fetch(self, url):
        self.calls.append(url)
        if url not in self.pages:
            raise RuntimeError("missing fixture")

    def read(self, url):
        return self.pages.get(url)


def entry(settings, key, slug):
    section = settings["instytucje"][key]["sections"][0]
    prefix = gov.SITES[key][2]
    url = f"https://{gov.SITES[key][1]}{prefix.rstrip('/')}/{slug}"
    if key == "pkw":
        url = section["url"] + "/" + slug
    return gov.ArchiveEntry(url, key, section["domains"], section["url"], section["url"])


def test_example_roundtrip_and_domain_consistency(tmp_path):
    settings = config(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    assert gov.load_config(path) == settings
    assert "ekologia_regulacyjna" in gov.DOMAINS
    assert len(settings["instytucje"]) == 7


@pytest.mark.parametrize("value", [-1, None, True, "10", 1.5])
def test_invalid_limit(tmp_path, value):
    settings = config(tmp_path)
    settings["pobieranie"]["max_pages_per_institution"] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError):
        gov.load_config(path)


@pytest.mark.parametrize("url", [
    "https://www.gov.pl.evil.example/web/zdrowie/a",
    "https://www.gov.pl@evil.example/web/zdrowie/a",
    "https://www.gov.pl/web/zdrowie-publiczne/a",
    "https://www.gov.pl/web/gis/a",
    "https://www.gov.pl/web/zdrowie/../gis/a",
    "https://www.gov.pl/web/zdrowie/%2e%2e/gis/a",
    "javascript:alert(1)",
    "mailto:someone@example.com",
])
def test_scope(url):
    assert not gov.in_scope(url, "mz")


def test_query_identity():
    url = gov.canonical_url(
        "?p_id=18&articleId=123&utm_source=x#test",
        "https://www.knf.gov.pl/komunikacja/komunikaty",
    )
    assert url == "https://www.knf.gov.pl/komunikacja/komunikaty?articleId=123&p_id=18"
    assert gov.canonical_url(
        "?page=2", "https://www.gov.pl/web/zdrowie/wiadomosci"
    ).endswith("?page=2")


def test_gov_sitemap_cap_across_sections_and_duplicates(tmp_path):
    settings = config(tmp_path)
    settings["pobieranie"]["max_pages_per_institution"] = 3
    institution = settings["instytucje"]["mz"]
    url = institution["sitemaps"][0]
    html = '<section class="site-map">'
    for section, slugs in zip(
        institution["sections"], [["a", "b"], ["b", "c", "d"], ["e"]]
    ):
        html += f'<li><a class="page-link" href="{section["url"]}">Branch</a><ul>'
        html += "".join(
            f'<li><a class="page-link" href="/web/zdrowie/{slug}">Doc</a></li>'
            for slug in slugs
        )
        html += "</ul></li>"
    html += "</section>"
    fetcher = FakeFetcher({url: html})
    rows = list(gov.enumerate_institution(fetcher, "mz", settings))
    assert [row.url.rsplit("/", 1)[-1] for row in rows] == ["a", "b", "c"]
    assert fetcher.calls == [url]


def test_zero_budget_no_discovery(tmp_path):
    settings = config(tmp_path)
    settings["instytucje"]["mz"]["max_pages"] = 0
    fetcher = FakeFetcher({})
    assert list(gov.enumerate_institution(fetcher, "mz", settings)) == []
    assert not fetcher.calls


def test_xml_cycles_foreign_hosts_and_limit(tmp_path):
    settings = config(tmp_path)
    institution = settings["instytucje"]["pkw"]
    base = "https://pkw.gov.pl"
    institution["sitemaps"] = [base + "/one.xml"]
    institution["sections"] = institution["sections"][:1]
    article_url = institution["sections"][0]["url"] + "/a"
    fetcher = FakeFetcher({
        base + "/one.xml": (
            "<sitemapindex><sitemap><loc>/two.xml</loc></sitemap>"
            "<sitemap><loc>/one.xml</loc></sitemap></sitemapindex>"
        ),
        base + "/two.xml": (
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            f"<url><loc>{article_url}</loc><lastmod>2026-01-01</lastmod></url>"
            "<url><loc>https://evil.example/a</loc></url>"
            f"<url><loc>{article_url}#copy</loc></url></urlset>"
        ),
        institution["sections"][0]["url"]: '<div class="first_level_list"></div>',
    })
    rows = list(gov.enumerate_institution(fetcher, "pkw", settings))
    assert len(rows) == 1 and rows[0].url == article_url and rows[0].lastmod == "2026-01-01"
    assert len(fetcher.calls) == len(set(fetcher.calls)) == 3

    settings["pobieranie"]["max_discovery_pages_per_institution"] = 1
    fetcher.calls = []
    assert list(gov.enumerate_institution(fetcher, "pkw", settings)) == []
    assert len(fetcher.calls) == 1


def test_pkw_pagination_and_cycle(tmp_path):
    settings = config(tmp_path)
    institution = settings["instytucje"]["pkw"]
    institution["sitemaps"] = []
    institution["sections"] = institution["sections"][:1]
    url = institution["sections"][0]["url"]
    fetcher = FakeFetcher({
        url: (
            f'<div class="first_level_list"><a href="{url}/a">A</a></div>'
            f'<div class="sites"><a href="{url}/2">2</a></div>'
        ),
        url + "/2": (
            f'<div class="first_level_list"><a href="{url}/b">B</a></div>'
            f'<div class="sites"><a href="{url}">1</a></div>'
        ),
    })
    rows = list(gov.enumerate_institution(fetcher, "pkw", settings))
    assert len(rows) == 2 and fetcher.calls == [url, url + "/2"]


def manifest(settings, entries):
    gov.write_jsonl(
        Path(settings["output_dir"]) / "gov_urls.jsonl",
        (asdict(item) for item in entries),
    )


def seed(fetcher, item, html):
    body, meta = fetcher.paths(item.url)
    body.write_text(html, encoding="utf-8")
    meta.write_text(json.dumps({
        "url": item.url,
        "fetched_at": "2001-02-03T04:05:06",
        "content_type": "text/html",
    }), encoding="utf-8")


def test_fetch_resume_cache_failures_and_total_cap(tmp_path, monkeypatch):
    settings = config(tmp_path)
    entries = (
        [entry(settings, "mz", slug) for slug in ["a", "b", "c"]]
        + [entry(settings, "gis", slug) for slug in ["a", "b", "c"]]
    )
    manifest(settings, entries)
    fetcher = gov.fetcher_from_config(settings)
    seed(fetcher, entries[0], "cached")
    calls = []

    def fetch(url):
        calls.append(url)
        if url == entries[1].url:
            raise RuntimeError("temporary failure")
        seed(fetcher, next(item for item in entries if item.url == url), "cached")

    monkeypatch.setattr(fetcher, "fetch", fetch)
    monkeypatch.setattr(gov, "fetcher_from_config", lambda _: fetcher)
    gov.cmd_fetch(settings)
    gov.cmd_fetch(settings)
    assert calls == [entries[1].url, entries[3].url, entries[4].url, entries[1].url]
    assert len(list(gov.selected_entries(settings))) == 4
    settings["instytucje"]["mz"]["max_pages"] = 1
    assert len(list(gov.selected_entries(settings))) == 3


TEXT = (
    "Publiczna informacja instytucji dotycząca danych oraz sposobu przeprowadzenia badania. "
    * 6
)


def article(body=TEXT):
    return (
        '<html lang="pl"><body><nav>BAD MENU</nav>'
        '<article class="article-area__article"><h2>Tytuł</h2>'
        '<p class="event-date">02.09.2026</p>'
        f'<div class="editor-content"><p>{body}</p></div>'
        '<a href="/attachment/test">Materiały PDF</a></article>'
        '<footer>BAD FOOTER</footer></body></html>'
    )


def test_parse_real_body_dates_and_attachments(tmp_path):
    settings = config(tmp_path)
    item = entry(settings, "mz", "a")
    record = gov.parse_article(article(), item, settings, {
        "fetched_at": "2001-02-03", "content_type": "text/html; charset=utf-8",
    })
    assert (
        record.rejected is None
        and record.published_at == "2026-09-02"
        and record.fetched_at == "2001-02-03"
    )
    assert "BAD MENU" not in record.text and "BAD FOOTER" not in record.text
    assert record.attachments == ["https://www.gov.pl/attachment/test"]
    assert record.text_chars == len(record.text)


def test_parse_pkw_date_whitespace_and_knf_updated_date(tmp_path):
    settings = config(tmp_path)
    html = (
        '<html lang="pl"><div class="right_side"><div class="desc">'
        f'<div class="default_font"><h1>Tytuł</h1><p>{TEXT}</p></div></div>'
        '<table class="change_table"><tr><td>Data  utworzenia</td>'
        '<td>02-06-2026 10:29</td></tr></table></div></html>'
    )
    record = gov.parse_article(html, entry(settings, "pkw", "a"), settings)
    assert record.published_at == "2026-06-02" and record.rejected is None
    html = (
        '<html lang="pl"><h1>Tytuł</h1>'
        '<span>Data aktualizacji: 4 września 2026</span>'
        f'<div class="editor"><p>{TEXT}</p></div></html>'
    )
    record = gov.parse_article(html, entry(settings, "knf", "a"), settings)
    assert record.modified_at == "2026-09-04" and record.published_at is None


def test_rejects_listing_pdf_and_language(tmp_path):
    settings = config(tmp_path)
    item = entry(settings, "mz", "a")
    listing = (
        '<html><article><h2>Lista</h2><div class="art-prev">'
        + TEXT + '</div></article></html>'
    )
    assert gov.parse_article(listing, item, settings).rejected == "missing_article_body"
    assert gov.parse_article(
        article(), item, settings, {"content_type": "application/pdf"}
    ).rejected == "non_html"
    assert gov.parse_article(
        article().replace('lang="pl"', 'lang="en"'), item, settings
    ).rejected == "non_polish"
    assert gov.parse_article(
        article("Zbyt krótki komunikat."), item, settings
    ).rejected == "too_short"


def test_table_headers_and_complex_tables(tmp_path):
    settings = config(tmp_path)
    item = entry(settings, "mz", "a")
    table = (
        '<table><tr><th>Rok</th><th>Liczba</th></tr>'
        '<tr><td>2026</td><td>42</td></tr></table>'
    )
    html = article().replace("</div><a", table + "</div><a")
    record = gov.parse_article(html, item, settings)
    assert "Rok: 2026; Liczba: 42" in record.text
    record = gov.parse_article(html.replace("<th>Rok", '<th colspan="2">Rok'), item, settings)
    assert record.skipped_complex_tables == 1 and "42" not in record.text


def test_parse_is_offline_duplicate_auditable_and_repeatable(tmp_path, monkeypatch):
    settings = config(tmp_path)
    entries = [entry(settings, "mz", slug) for slug in ["a", "b", "c"]]
    manifest(settings, entries)
    fetcher = gov.fetcher_from_config(settings)
    for item in entries:
        seed(fetcher, item, article())

    def no_network(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(fetcher, "fetch", no_network)
    monkeypatch.setattr(fetcher, "allowed", no_network)
    monkeypatch.setattr(gov, "fetcher_from_config", lambda _: fetcher)
    gov.cmd_parse(settings)
    path = Path(settings["output_dir"]) / "gov_records.jsonl"
    first = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in first.splitlines()]
    assert (
        len(rows) == 2
        and rows[0]["rejected"] is None
        and rows[1]["rejected"] == "exact_duplicate"
    )
    assert (
        rows[1]["duplicate_of"] == rows[0]["id"]
        and rows[0]["fetched_at"] == "2001-02-03T04:05:06"
    )
    gov.cmd_parse(settings)
    assert path.read_text(encoding="utf-8") == first
    settings["instytucje"]["mz"]["max_pages"] = 1
    gov.cmd_parse(settings)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_repository_config_selects_seven_institutions_with_1500_page_ceiling():
    path = Path(__file__).resolve().parents[1] / "config" / "gov.yaml"
    settings = gov.load_config(path)
    assert set(settings["instytucje"]) == {"mz", "gis", "mswia", "pkw", "knf", "rcb", "gus"}
    assert settings["pobieranie"]["max_pages_per_institution"] == 1500
    assert settings["pobieranie"]["respect_robots"] is True
    assert settings["pobieranie"]["delay"] >= 2
    for key, institution in settings["instytucje"].items():
        if key == "gus":
            assert institution["max_pages"] is None
            assert institution["fetch_status"] == "ready"
        else:
            assert institution.get("max_pages", 1500) == 1500


def test_repository_config_has_explicit_criterion_a_mapping():
    path = Path(__file__).resolve().parents[1] / "config" / "gov.yaml"
    institutions = gov.load_config(path)["instytucje"]
    expected_domains = {
        "mz": {"zdrowie_publiczne"},
        "gis": {"zdrowie_publiczne"},
        "mswia": {"bezpieczenstwo_panstwa"},
        "pkw": {"procesy_wyborcze"},
        "knf": {"nadzor_finansowy"},
        "rcb": {"ratownictwo_kryzysowe"},
        "gus": {"zdrowie_publiczne", "nadzor_finansowy", "ekologia_regulacyjna"},
    }
    for institution, domains in expected_domains.items():
        sections = institutions[institution]["sections"]
        assert {domain for section in sections for domain in section.get("domains", [])} == domains
        assert all(gov.in_scope(section["url"], institution) for section in sections)
