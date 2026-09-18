"""Smoke test for the caching layer. Runs offline, no network needed."""

from pathlib import Path

from src.common.http import CachedFetcher


def test_cache_roundtrip(tmp_path: Path) -> None:
    fetcher = CachedFetcher("test", cache_root=tmp_path)
    url = "https://example.org/a"

    assert not fetcher.is_cached(url)

    # Simulate a stored response without touching the network.
    body_path, meta_path = fetcher.paths(url)
    body_path.write_text("<html>test</html>", encoding="utf-8")
    meta_path.write_text('{"url": "https://example.org/a", "status": 200}', encoding="utf-8")

    assert fetcher.is_cached(url)
    assert fetcher.read(url) == "<html>test</html>"

    cached = list(fetcher.iter_cached())
    assert cached == [("https://example.org/a", "<html>test</html>")]


def test_distinct_urls_get_distinct_paths(tmp_path: Path) -> None:
    fetcher = CachedFetcher("test", cache_root=tmp_path)
    a, _ = fetcher.paths("https://example.org/a")
    b, _ = fetcher.paths("https://example.org/b")
    assert a != b
