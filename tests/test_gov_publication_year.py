"""The GUS cutoff uses release dates, never the period described by statistics."""

from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import Mock

from src.corpus import gov
from tests.test_gov_pdf import setup_crawl, store_html


def publication(title, day):
    return ('<article class="news-module"><h2 class="title">' + title + '</h2>'
            '<section class="block-content"><table><tr><td>Data publikacji:</td>'
            '<td>' + day + '</td></tr><tr><td>Data modyfikacji:</td>'
            '<td>01.01.2026</td></tr></table></section></article>')


def test_publication_date_is_not_reference_year_or_modification_date():
    assert gov.gus_publication_metadata(publication('Ochrona zdrowia w 2018 roku', '31.03.2020')) == (
        'Ochrona zdrowia w 2018 roku', '2020-03-31',
    )
    assert gov.gus_publication_metadata(publication('Ochrona zdrowia w 2020 roku', '31.12.2019'))[1] == '2019-12-31'


def test_archive_traversal_skips_old_cached_publication_and_retains_2020_boundary(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    section = config['instytucje']['gus']['sections'][0]
    config['instytucje']['gus']['min_publication_year'] = 2020
    old = gov.ArchiveEntry(section['url'] + 'old,1,2.html', 'gus', section['domains'], entries[0].url, section['url'])
    boundary = gov.ArchiveEntry(section['url'] + 'boundary,1,3.html', 'gus', section['domains'], entries[0].url, section['url'])
    store_html(fetcher, entries[0], '<div class="date">01.01.2026</div>'
               f'<div class="archive"><h2>2018</h2><a href="{old.url}">Old</a>'
               f'<a href="{boundary.url}">Ochrona zdrowia w 2018 roku</a></div>')
    store_html(fetcher, old, '<div class="date">31.12.2019</div><a href="/download/old.pdf">PDF</a>')
    store_html(fetcher, boundary, '<div class="date">01.01.2020</div><a href="/download/valid.pdf">PDF</a>')
    fetcher.fetch = Mock(wraps=fetcher.fetch)
    fetcher.session.get = Mock(side_effect=AssertionError('No PDF fetch in enumeration'))
    result, report = gov.enumerate_pdf_inventory(fetcher, config, entries)
    assert {e.url for e in result} == {entries[0].url, boundary.url}
    assert report['pdf_unique'] == 1
    assert report['excluded_before_year'][0]['url'] == old.url
    assert old.url not in [call.args[0] for call in fetcher.fetch.call_args_list]
    assert report['min_publication_year'] == {k: spec.get('min_publication_year') for k, spec in config['instytucje'].items()}


def test_legacy_manifest_cannot_bypass_publication_floor(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    store_html(fetcher, entries[0], '<div class="date">31.12.2019</div><a href="/download/old.pdf">PDF</a>')
    fetcher.session.get = Mock(side_effect=AssertionError('Old publication must not fetch PDF'))
    assert list(gov.selected_entries(config)) == []
    gov.cmd_fetch(config)
    fetcher.session.get.assert_not_called()


def test_date_unknown_is_excluded_but_dated_children_remain_discoverable(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    parent = entries[0]
    child = gov.ArchiveEntry(parent.section_url + 'child,1,2.html', 'gus', parent.domains,
                             parent.url, parent.section_url)
    store_html(fetcher, parent, f'<a href="/download/unknown.pdf">PDF</a><a href="{child.url}">Wydanie</a>',
               published_at=None)
    store_html(fetcher, child, '<a href="/download/dated.pdf">PDF</a>')
    fetcher.session.get = Mock(side_effect=AssertionError('Enumeration must not fetch PDFs'))
    result, report = gov.enumerate_pdf_inventory(fetcher, config, entries)
    assert [e.url for e in result] == [child.url]
    assert report['publication_date_unknown'] == []
    assert report['excluded_missing_publication_date'][0]['url'] == parent.url
    assert report['pdf_unique'] == 1
    output = Path(config['output_dir'])
    assert json.loads((output / 'gov_date_exclusions.jsonl').read_text())['reason'] == 'missing_publication_date'
    assert json.loads((output / 'gov_pdf_urls.jsonl').read_text())['parent_url'] == child.url
    fetcher.session.get.assert_not_called()


def test_legacy_manifest_cannot_admit_undated_cached_page_to_fetch_or_parse(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    entry = entries[0]
    entry.published_at = '2026-01-01'  # A listing date cannot override the publication page.
    gov.write_jsonl(Path(config['output_dir']) / 'gov_urls.jsonl', iter([asdict(entry)]))
    store_html(fetcher, entry, '<a href="/download/unknown.pdf">PDF</a>', published_at=None)
    fetcher.session.get = Mock(side_effect=AssertionError('Excluded page must not fetch PDFs'))
    assert list(gov.selected_entries(config)) == []
    gov.cmd_fetch(config)
    gov.cmd_parse(config)
    assert (Path(config['output_dir']) / 'gov_records.jsonl').read_text() == ''
    assert gov.parse_article(fetcher.read(entry.url), entry, config).rejected == 'missing_publication_date'
    fetcher.session.get.assert_not_called()


def test_newly_fetched_undated_page_does_not_download_attachments(tmp_path, monkeypatch):
    config, entries, fetcher = setup_crawl(tmp_path, monkeypatch)
    from tests.test_gov_pdf import response
    html = publication('Wskaźniki od 1982 roku', '').replace(
        '</section>', '<a href="/download/unknown.pdf">PDF</a></section>')
    fetcher.session.get = Mock(return_value=response(html.encode(), 'text/html'))
    gov.cmd_fetch(config)
    fetcher.session.get.assert_called_once_with(entries[0].url, timeout=30)
    rows = [json.loads(line) for line in (Path(config['output_dir']) / 'gov_downloads.jsonl').read_text().splitlines()]
    assert rows[-1]['counts']['missing_publication_date'] == 1


def test_existing_gus_parser_uses_publication_table_date(tmp_path, monkeypatch):
    config, entries, _ = setup_crawl(tmp_path, monkeypatch)
    html = publication('Zdrowie w 2018 roku', '31.03.2020')
    assert gov.parse_article(html, entries[0], config).published_at == '2020-03-31'


def test_listing_date_prunes_old_publication_before_fetch(tmp_path):
    config = gov.example_config()
    spec = config['instytucje']['gus']
    section = spec['sections'][0]
    spec['sitemaps'] = []
    spec['sections'] = [section]
    old = section['url'] + 'old,1,1.html'
    valid = section['url'] + 'statistics-2018,1,2.html'
    html = '<div class="list-module"><table><tbody>'
    for url, day in [(old, '31.12.2019'), (valid, '01.01.2020')]:
        html += f'<tr><td>1</td><td>Publikacja</td><td><a href="{url}">Title</a></td><td>{day}</td></tr>'
    html += '</tbody></table></div>'
    fetcher = Mock()
    fetcher.is_cached.return_value = False
    fetcher.read.return_value = html
    entries = list(gov.enumerate_institution(fetcher, 'gus', config))
    assert [e.url for e in entries] == [valid]
    assert entries[0].published_at == '2020-01-01'
    fetcher.fetch.assert_called_once_with(section['url'])
