"""Offline coverage for binary responses and backwards-compatible text caches."""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from src.common.http import CachedFetcher


def cached_response(tmp_path, payload, content_type, encoding=None):
    fetcher = CachedFetcher("test", cache_root=tmp_path, respect_robots=False, delay=0)
    response = requests.Response()
    response.status_code = 200
    response._content = payload
    response.headers["Content-Type"] = content_type
    response.encoding = encoding
    fetcher.session.get = Mock(return_value=response)
    return fetcher


def test_pdf_preserves_bytes_and_cache_hit_never_requests_again(tmp_path: Path) -> None:
    url = "https://stat.gov.pl/download/123"
    payload = b"%PDF-1.7\n\x00\xff\xfe\x80\r\n%%EOF\n"
    fetcher = cached_response(tmp_path, payload, "application/pdf")

    first = fetcher.fetch(url)
    assert first.path.suffix == ".pdf"
    assert first.path.read_bytes() == payload
    assert fetcher.read_bytes(url) == payload
    assert fetcher.is_cached(url)
    metadata = json.loads(fetcher.paths(url)[1].read_text())
    assert metadata["is_binary"] is True
    assert metadata["encoding"] is None
    assert metadata["body_file"] == first.path.name

    # Cache reads must also work after restarting the process.
    restarted = CachedFetcher("test", cache_root=tmp_path)
    restarted.session.get = Mock(side_effect=AssertionError("Unexpected HTTP request"))
    second = restarted.fetch(url)
    assert second.from_cache
    assert second.path == first.path
    assert restarted.read_bytes(url) == payload
    with pytest.raises(ValueError, match="read_bytes"):
        restarted.read(url)
    assert list(restarted.iter_cached()) == []
    assert restarted.stats() == {"cached_pages": 1}
    fetcher.session.get.assert_called_once()
    restarted.session.get.assert_not_called()


def test_non_utf8_text_preserves_original_bytes_and_decodes_offline(tmp_path: Path) -> None:
    url = "https://example.org/page"
    text = "<html>Zażółć gęślą jaźń</html>"
    payload = text.encode("iso-8859-2")
    fetcher = cached_response(tmp_path, payload, "text/html; charset=iso-8859-2", "iso-8859-2")

    result = fetcher.fetch(url)
    assert result.path.suffix == ".html"
    assert result.path.read_bytes() == payload
    assert fetcher.read_bytes(url) == payload
    assert fetcher.read(url) == text
    assert list(fetcher.iter_cached()) == [(url, text)]


def test_legacy_html_is_read_without_refetching(tmp_path: Path) -> None:
    url = "https://demagog.org.pl/article"
    fetcher = CachedFetcher("test", cache_root=tmp_path)
    body, metadata = fetcher.paths(url)
    body.write_text("Zażółć gęślą jaźń", encoding="utf-8")
    metadata.write_text(json.dumps({"url": url, "status": 200}), encoding="utf-8")
    fetcher.session.get = Mock(side_effect=AssertionError("Unexpected HTTP request"))

    assert fetcher.fetch(url).from_cache
    assert fetcher.read(url) == "Zażółć gęślą jaźń"
    assert fetcher.read_bytes(url) == "Zażółć gęślą jaźń".encode()
    assert list(fetcher.iter_cached()) == [(url, "Zażółć gęślą jaźń")]
    fetcher.session.get.assert_not_called()


@pytest.mark.parametrize(
    ("content_type", "url", "suffix", "binary"),
    [
        ("application/pdf; version=1.7", "https://example.org/file", ".pdf", True),
        ("text/html", "https://example.org/file.pdf", ".html", False),
        ("application/octet-stream", "https://example.org/file.pdf?download=1", ".pdf", True),
        ("application/octetstream", "https://stat.gov.pl/download/file.pdf", ".pdf", True),
        ("application/octet-stream", "https://example.org/file", ".bin", True),
        ("image/png", "https://example.org/file", ".png", True),
        ("text/plain", "https://example.org/file", ".txt", False),
        ("application/xml", "https://example.org/file", ".xml", False),
        ("", "https://example.org/file", ".html", False),
    ],
)
def test_extension_and_binary_flag_follow_content_type(
    tmp_path: Path, content_type: str, url: str, suffix: str, binary: bool
) -> None:
    fetcher = cached_response(tmp_path, b"response", content_type)
    result = fetcher.fetch(url)
    assert result.path.suffix == suffix
    assert json.loads(fetcher.paths(url)[1].read_text())["is_binary"] is binary


def test_json_payload_does_not_collide_with_metadata(tmp_path: Path) -> None:
    url = "https://example.org/api"
    payload = b'{"arbitrary": "response"}'
    fetcher = cached_response(tmp_path, payload, "application/json", "utf-8")
    result = fetcher.fetch(url)

    assert result.path.name.endswith(".body.json")
    assert result.path != fetcher.paths(url)[1]
    assert fetcher.read_bytes(url) == payload
    assert list(fetcher.iter_cached()) == [(url, payload.decode())]
    assert fetcher.stats() == {"cached_pages": 1}


def test_force_fetch_can_change_body_type(tmp_path: Path) -> None:
    url = "https://example.org/file"
    fetcher = cached_response(tmp_path, b"old HTML", "text/html")
    old = fetcher.fetch(url)
    response = fetcher.session.get.return_value
    response._content = b"%PDF-1.7\n\xff"
    response.headers["Content-Type"] = "application/pdf"

    new = fetcher.fetch(url, force=True)
    assert new.path != old.path
    assert fetcher.paths(url)[0] == new.path
    assert fetcher.read_bytes(url) == response.content
    assert list(fetcher.iter_cached()) == []
    assert fetcher.stats() == {"cached_pages": 1}


def test_interrupted_metadata_write_leaves_no_complete_cache_or_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://example.org/file"
    fetcher = cached_response(tmp_path, b"%PDF-1.7\n\xff", "application/pdf")
    original_replace = os.replace

    def fail_metadata(source, destination):
        if destination.suffix == ".json":
            raise OSError("Interrupted metadata publication")
        return original_replace(source, destination)

    monkeypatch.setattr("src.common.http.os.replace", fail_metadata)
    with pytest.raises(OSError, match="Interrupted"):
        fetcher.fetch(url)

    assert not fetcher.is_cached(url)
    assert list(fetcher.dir.glob(".*")) == []
    assert not list(fetcher.dir.glob("*.json"))
    assert next(fetcher.dir.glob("*.pdf")).read_bytes() == b"%PDF-1.7\n\xff"


def test_missing_cache_reads_return_none(tmp_path: Path) -> None:
    fetcher = CachedFetcher("test", cache_root=tmp_path)
    assert fetcher.read("https://example.org/missing") is None
    assert fetcher.read_bytes("https://example.org/missing") is None
