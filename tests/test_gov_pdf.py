"""PDF acquisition is independent of offline extraction and text length filters."""

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import requests
import pytest

from src.corpus import gov


def setup_crawl(tmp_path, monkeypatch, slugs=("a",)):
    config = gov.example_config()
    config["instytucje"]["gus"]["mapping_status"] = "approved"
    config["instytucje"]["gus"]["fetch_status"] = "ready"
    config["output_dir"] = str(tmp_path / "corpus")
    config["pobieranie"]["cache_root"] = str(tmp_path / "raw")
    section = config["instytucje"]["gus"]["sections"][0]
    entries = [gov.ArchiveEntry(
        section["url"] + slug + ",1,1.html", "gus", section["domains"],
        section["url"], section["url"],
    ) for slug in slugs]
    gov.write_jsonl(Path(config["output_dir"]) / "gov_urls.jsonl", (asdict(e) for e in entries))
    fetcher = gov.fetcher_from_config(config)
    monkeypatch.setattr(gov, "fetcher_from_config", lambda _: fetcher)
    monkeypatch.setattr(fetcher, "allowed", lambda _: True)
    monkeypatch.setattr(fetcher, "_wait", lambda _: None)
    return config, entries, fetcher


def store_html(fetcher, entry, links, published_at="01.01.2026"):
    body, meta = fetcher.paths(entry.url)
    html = '<html lang="pl"><article class="news-module"><h2 class="title">Raport</h2>'
    date = f'<div class="date">{published_at}</div>' if published_at else ''
    html += '<section class="block-content"><p>Krótki opis.</p>' + links + date + '</section></article></html>'
    body.write_text(html, encoding="utf-8")
    meta.write_text(json.dumps({
        "url": entry.url, "content_type": "text/html", "fetched_at": "2026-09-06T10:00:00",
    }), encoding="utf-8")


def response(payload, content_type="application/pdf"):
    result = requests.Response()
    result.status_code = 200
    result._content = payload
    result.headers["Content-Type"] = content_type
    return result


def test_cached_short_page_fetches_pdf_before_any_extraction(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    config["instytucje"]["gus"]["sections"][0]["domains"] = [
        "zdrowie_publiczne", "ratownictwo_kryzysowe",
    ]
    pdf = "https://stat.gov.pl/download/raport.pdf"
    payload = b"%PDF-1.7\n\xff\x00\x81\n%%EOF"
    store_html(fetcher, entries[0], '<div class="files"><a href="/download/raport.pdf">PDF</a></div>')
    fetcher.session.get = Mock(return_value=response(payload))
    monkeypatch.setattr(gov.trafilatura, "extract", Mock(side_effect=AssertionError("No extraction during fetch")))

    gov.cmd_fetch(config)

    assert fetcher.paths(pdf)[0].suffix == ".pdf"
    assert fetcher.read_bytes(pdf) == payload
    assert fetcher.session.get.call_count == 1
    rows = [json.loads(line) for line in (Path(config["output_dir"]) / "gov_downloads.jsonl").read_text().splitlines()]
    assert rows[0]["config"] == config
    attachment = next(row for row in rows if row.get("kind") == "pdf")
    assert attachment["parent_url"] == entries[0].url
    assert attachment["domains"] == ["zdrowie_publiczne", "ratownictwo_kryzysowe"]
    assert "domain" not in attachment
    assert attachment["institution_id"] == "gus"
    assert attachment["status"] == "fetched"
    assert attachment["sha256"]

    fetcher.session.get = Mock(side_effect=AssertionError("No HTTP on resume"))
    gov.cmd_fetch(config)
    fetcher.session.get.assert_not_called()


def test_shared_pdf_downloads_once_but_preserves_each_parent(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch, ("a", "b"))
    for entry in entries:
        store_html(fetcher, entry, '<div class="files archive"><a href="/download/shared.pdf">PDF</a></div>')
    fetcher.session.get = Mock(return_value=response(b"%PDF-1.7\nshared"))
    gov.cmd_fetch(config)
    assert fetcher.session.get.call_count == 1
    rows = [json.loads(line) for line in (Path(config["output_dir"]) / "gov_downloads.jsonl").read_text().splitlines()]
    parents = {row["parent_url"] for row in rows if row.get("kind") == "pdf"}
    assert parents == {entry.url for entry in entries}


def test_pdf_discovery_scope_and_extensionless_link(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    store_html(fetcher, entries[0], '''
        <a href="/download/current.pdf">PDF</a>
        <a href="/download/current.pdf#page=2">Duplicate</a>
        <a href="/download/id" type="application/pdf">Report</a>
        <a href="/download/name" download="report.pdf">Report</a>
        <a href="https://evil.example/a.pdf">Foreign PDF</a>
        <a href="/download/table.xlsx">Spreadsheet</a>
    ''')
    assert gov.pdf_urls(fetcher.read(entries[0].url), entries[0]) == [
        "https://stat.gov.pl/download/current.pdf", "https://stat.gov.pl/download/id",
        "https://stat.gov.pl/download/name",
    ]


def test_html_error_page_is_not_counted_as_pdf(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    store_html(fetcher, entries[0], '<a href="/download/missing.pdf">PDF</a>')
    fetcher.session.get = Mock(return_value=response(b"<html>Not found</html>", "text/html"))
    gov.cmd_fetch(config)
    rows = [json.loads(line) for line in (Path(config["output_dir"]) / "gov_downloads.jsonl").read_text().splitlines()]
    assert next(row for row in rows if row.get("kind") == "pdf")["status"] == "not_pdf"
    assert rows[-1]["counts"]["pdf_not_pdf"] == 1


def test_failed_pdf_is_retried_from_cached_parent(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    store_html(fetcher, entries[0], '<a href="/download/retry.pdf">PDF</a>')
    failure = response(b"Unavailable")
    failure.status_code = 404
    fetcher.session.get = Mock(return_value=failure)
    gov.cmd_fetch(config)
    assert not fetcher.is_cached("https://stat.gov.pl/download/retry.pdf")
    fetcher.session.get = Mock(return_value=response(b"%PDF-1.7\nrecovered"))
    gov.cmd_fetch(config)
    assert fetcher.is_cached("https://stat.gov.pl/download/retry.pdf")
    fetcher.session.get.assert_called_once()


@pytest.mark.parametrize("institution", ["mz", "gis", "mswia", "rcb", "pkw", "knf"])
def test_all_six_institutions_save_pdf_bytes_from_cached_html(tmp_path, monkeypatch, institution):
    config, _, fetcher = setup_crawl(tmp_path, monkeypatch)
    section = config["instytucje"][institution]["sections"][0]
    url = section["url"] + ("?articleId=100" if institution == "knf" else "/komunikat")
    entry = gov.ArchiveEntry(url, institution, section["domains"], section["url"], section["url"])
    gov.write_jsonl(Path(config["output_dir"]) / "gov_urls.jsonl", iter([asdict(entry)]))
    host = gov.SITES[institution][1]
    pdf = f"https://{host}/attachment/test" if institution in {"mz", "gis", "mswia", "rcb"} else f"https://{host}/raport.pdf"
    link = f'<a href="{pdf}" aria-label="Pobierz plik. Format: pdf">Raport</a>'
    wrapper = ('<article class="article-area__article">{}</article>' if institution in {"mz", "gis", "mswia", "rcb"}
               else '<div class="right_side"><div class="downloads">{}</div></div>' if institution == "pkw"
               else '<div class="editor">{}</div>')
    body, meta = fetcher.paths(url)
    body.write_text(wrapper.format(link), encoding="utf-8")
    meta.write_text(json.dumps({"url": url, "content_type": "text/html"}), encoding="utf-8")
    payload = b"%PDF-1.7\n\xff\x00\x81\n%%EOF"
    fetcher.session.get = Mock(return_value=response(payload))
    monkeypatch.setattr(gov.trafilatura, "extract", Mock(side_effect=AssertionError("Extraction forbidden")))
    gov.cmd_fetch(config)
    assert fetcher.read_bytes(pdf) == payload
    assert fetcher.paths(pdf)[0].suffix == ".pdf"
    fetcher.session.get.assert_called_once_with(pdf, timeout=30)


def test_pending_limit_prevents_any_gus_fetch(tmp_path, monkeypatch):
    config, _, fetcher = setup_crawl(tmp_path, monkeypatch)
    config["instytucje"]["gus"]["fetch_status"] = "pending_limit"
    fetcher.session.get = Mock(side_effect=AssertionError("Fetch must wait for ceiling"))
    gov.cmd_fetch(config)
    fetcher.session.get.assert_not_called()


def test_inventory_follows_archives_and_counts_pdfs_without_downloading(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    section = config["instytucje"]["gus"]["sections"][0]
    older = gov.ArchiveEntry(section["url"] + "older,1,2.html", "gus", section["domains"], entries[0].url, section["url"])
    excluded = "https://stat.gov.pl/obszary-tematyczne/edukacja/edukacja/report,1,1.html"
    store_html(fetcher, entries[0], f'<a href="{older.url}">Archiwum</a><a href="/download/shared.pdf">PDF</a><a href="{excluded}">Excluded</a>')
    store_html(fetcher, older, '<a href="/download/shared.pdf">PDF</a><a href="/download/older.pdf">PDF</a>')
    fetcher.session.get = Mock(side_effect=AssertionError("PDF download forbidden"))
    result, report = gov.enumerate_pdf_inventory(fetcher, config, entries)
    assert {e.url for e in result} == {entries[0].url, older.url}
    assert report["pdf_unique"] == 2
    assert report["binary_downloads"] == 0
    assert report["errors"] == []
    assert report["sections"][0]["html"] == 2
    assert report["sections"][0]["pdf"] == 2
    assert len((Path(config["output_dir"]) / "gov_pdf_urls.jsonl").read_text().splitlines()) == 3
    fetcher.session.get.assert_not_called()


def test_inventory_includes_indicator_directory_and_its_pdf(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    section = config["instytucje"]["gus"]["sections"][0]
    directory = section["url"] + "tablice/"
    store_html(fetcher, entries[0], f'<a href="{directory}">Tablice</a>')
    body, meta = fetcher.paths(directory)
    body.write_text('<div class="page-content"><div class="module"><h2 class="title">Tablice</h2>'
                    '<div class="block-content"><div class="date">01.01.2026</div><p>' + 'Opis wskaźnika. ' * 30 + '</p>'
                    '<a href="/download/table.pdf">PDF</a></div></div></div>', encoding="utf-8")
    meta.write_text(json.dumps({"url": directory, "content_type": "text/html"}), encoding="utf-8")
    fetcher.session.get = Mock(side_effect=AssertionError("No PDF fetch"))
    result, report = gov.enumerate_pdf_inventory(fetcher, config, entries)
    assert report["sections"][0]["html"] == 2
    assert report["sections"][0]["pdf"] == 1
    assert report["errors"] == []
    indicator = next(e for e in result if e.url == directory)
    assert gov.parse_article(fetcher.read(directory), indicator, config).rejected is None
    fetcher.session.get.assert_not_called()
