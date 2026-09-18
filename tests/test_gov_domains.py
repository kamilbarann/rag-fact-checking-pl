"""Corpus domain lists are an acquisition filter, including for old manifests."""

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.corpus import gov


def settings(tmp_path):
    config = gov.example_config()
    config["output_dir"] = str(tmp_path / "corpus")
    config["pobieranie"]["cache_root"] = str(tmp_path / "raw")
    config["pobieranie"]["max_pages_per_institution"] = 20
    gus = config["instytucje"]["gus"]
    gus["mapping_status"] = "approved"
    gus["sections"] = [
        {"url": "https://stat.gov.pl/obszary-tematyczne/zdrowie/zdrowie/",
         "domains": ["zdrowie_publiczne", "ratownictwo_kryzysowe"]},
        {"url": "https://stat.gov.pl/obszary-tematyczne/ludnosc/trwanie-zycia/",
         "domains": []},
        {"url": "https://stat.gov.pl/obszary-tematyczne/ceny-handel/ceny/"},
    ]
    return config


def article_entry(config, section_index=0):
    section = config["instytucje"]["gus"]["sections"][section_index]
    return gov.ArchiveEntry(
        section["url"] + "raport,1,1.html", "gus", list(section.get("domains", [])),
        section["url"], section["url"],
    )


def manifest(config, entries):
    gov.write_jsonl(Path(config["output_dir"]) / "gov_urls.jsonl", (asdict(e) for e in entries))


def test_enumeration_never_fetches_empty_missing_or_unknown_sections(tmp_path):
    config = settings(tmp_path)
    gus = config["instytucje"]["gus"]
    sitemap = gus["sitemaps"][0]
    entries = [article_entry(config, i) for i in range(3)]
    unknown = "https://stat.gov.pl/obszary-tematyczne/nieznany/raport,1,1.html"
    html = '<main>' + ''.join(f'<a href="{e.url}">Raport</a>' for e in entries)
    html += f'<a href="{unknown}">Unknown</a></main>'
    pages = {sitemap: html, gus["sections"][0]["url"]: '<div class="list-module"></div>'}
    fetcher = Mock()
    fetcher.read.side_effect = pages.__getitem__

    result = list(gov.enumerate_institution(fetcher, "gus", config))

    assert [e.url for e in result] == [entries[0].url]
    assert result[0].domains == ["zdrowie_publiczne", "ratownictwo_kryzysowe"]
    assert [call.args[0] for call in fetcher.fetch.call_args_list] == list(pages)


def test_excluded_subsection_overrides_included_parent_even_for_next_link(tmp_path):
    config = settings(tmp_path)
    gus = config["instytucje"]["gus"]
    parent = gus["sections"][0]["url"]
    blocked = parent + "wykluczona/"
    gus["sections"].append({"url": blocked, "domains": []})
    gus["sitemaps"] = []
    fetcher = Mock()
    fetcher.read.return_value = (
        f'<div class="list-module"><a href="{blocked}raport,1,1.html">Excluded</a></div>'
        f'<a rel="next" href="{blocked}">Next</a>'
    )
    assert list(gov.enumerate_institution(fetcher, "gus", config)) == []
    fetcher.fetch.assert_called_once_with(parent)


def test_no_mapped_sections_means_no_sitemap_download(tmp_path):
    config = settings(tmp_path)
    config["instytucje"]["gus"]["sections"][0]["domains"] = []
    fetcher = Mock()
    assert list(gov.enumerate_institution(fetcher, "gus", config)) == []
    fetcher.fetch.assert_not_called()


def test_pending_approval_blocks_enumeration_and_fetch_from_existing_manifest(tmp_path, monkeypatch):
    config = settings(tmp_path)
    manifest(config, [article_entry(config)])
    config["instytucje"]["gus"]["mapping_status"] = "pending_approval"
    fetcher = gov.fetcher_from_config(config)
    fetcher.fetch = Mock(side_effect=AssertionError("Unapproved crawl"))
    monkeypatch.setattr(gov, "fetcher_from_config", lambda _: fetcher)
    assert list(gov.enumerate_institution(fetcher, "gus", config)) == []
    assert list(gov.selected_entries(config)) == []
    gov.cmd_fetch(config)
    fetcher.fetch.assert_not_called()


def test_legacy_manifest_is_relabelled_and_newly_excluded_pages_are_skipped(tmp_path):
    config = settings(tmp_path)
    entries = [article_entry(config, i) for i in range(3)]
    rows = []
    for entry in entries:
        row = asdict(entry)
        row.pop("domains")
        row["domain"] = "zdrowie_publiczne"
        rows.append(row)
    gov.write_jsonl(Path(config["output_dir"]) / "gov_urls.jsonl", iter(rows))

    selected = list(gov.selected_entries(config))
    assert len(selected) == 1
    assert selected[0].domains == ["zdrowie_publiczne", "ratownictwo_kryzysowe"]
    assert "domain" not in asdict(selected[0])


def test_parser_retains_all_corpus_domains(tmp_path):
    config = settings(tmp_path)
    entry = article_entry(config)
    html = '<html lang="pl"><article class="news-module"><h2 class="title">Raport</h2>'
    html += '<section class="block-content"><p>' + 'Publiczny raport o służbach ratunkowych. ' * 20
    html += '</p><div class="date">01.01.2026</div></section></article></html>'
    record = gov.parse_article(html, entry, config)
    assert record.rejected is None
    assert record.domains == entry.domains
    assert record.domains is not entry.domains
    assert "domain" not in asdict(record)


@pytest.mark.parametrize("domains", ["zdrowie_publiczne", None, ["unknown"], [["zdrowie_publiczne"]]])
def test_invalid_domain_lists_are_rejected(tmp_path, domains):
    config = settings(tmp_path)
    config["instytucje"]["gus"]["sections"][0]["domains"] = domains
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="domains"):
        gov.load_config(path)


def test_scalar_configuration_requires_explicit_migration(tmp_path):
    config = settings(tmp_path)
    section = config["instytucje"]["gus"]["sections"][0]
    section["domain"] = section.pop("domains")[0]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="scalar domain"):
        gov.load_config(path)


def test_approved_inventory_has_nine_mapped_and_57_explicit_exclusions():
    config = gov.example_config()
    gus = config["instytucje"]["gus"]
    assert gus["mapping_status"] == "approved"
    assert len(gus["sections"]) == 66
    assert sum(bool(s.get("domains")) for s in gus["sections"]) == 9
    assert sum(not s.get("domains") for s in gus["sections"]) == 57
    assert len(gus["excluded_collections"]) == 4
    assert all(s.get("name") and s.get("area") for s in gus["sections"])
