"""Cached HTTP fetching with rate limiting and robots.txt checks.

Every response is written to disk under data/raw/<namespace>/ and keyed by URL hash.
Parsers must read from the cache, never from the network. This means a parser bug
costs a re-parse, not a re-crawl.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import tempfile
import time
import urllib.robotparser as robotparser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

# Identifies the crawler and gives site owners a contact address, as declared
# in section 3.2.1 of the thesis. Change the address if you prefer another one.
USER_AGENT = (
    "AGH-WH-thesis-crawler/1.0 "
    "(+kamil.baranxkn@gmail.com; master's thesis research, automatic fact-checking)"
)

CACHE_ROOT = Path("data/raw")


def _response_format(content_type: str, url: str) -> tuple[str, bool]:
    """Choose a body extension and whether the response requires binary reads."""
    mime = content_type.split(";", 1)[0].strip().lower()
    textual = (
        not mime
        or mime.startswith("text/")
        or mime in {"application/json", "application/xml", "application/javascript"}
        or mime.endswith(("+json", "+xml"))
    )
    extensions = {
        "": ".html",
        "text/html": ".html",
        "application/xhtml+xml": ".html",
        "application/pdf": ".pdf",
        "application/json": ".json",
        "text/plain": ".txt",
        "application/xml": ".xml",
        "text/xml": ".xml",
        "image/jpeg": ".jpg",
    }
    extension = extensions.get(mime) or mimetypes.guess_extension(mime)
    if mime in {"application/octet-stream", "application/octetstream"}:
        # Some attachment servers use the generic MIME type even for PDFs.
        # GUS also serves the nonstandard spelling without the hyphen.
        suffix = Path(urlparse(url).path).suffix.lower()
        if suffix in {".pdf", ".zip", ".gz", ".doc", ".docx", ".xls", ".xlsx"}:
            extension = suffix
    if not extension:
        extension = ".txt" if textual else ".bin"
    # The bare .json name belongs to cache metadata, not response payloads.
    if extension == ".json":
        extension = ".body.json"
    return extension, not textual


def _atomic_write(path: Path, content: bytes) -> None:
    """Publish a complete file and flush both its data and directory entry."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass
class FetchResult:
    url: str
    path: Path
    from_cache: bool
    status: int | None


class RobotsDenied(Exception):
    """Raised when robots.txt disallows the requested path."""


class CachedFetcher:
    """Fetches URLs politely and caches every response on disk.

    Args:
        namespace: subdirectory under the cache root, e.g. "demagog" or "gov".
        delay: seconds between two live requests to the same host.
        respect_robots: when True, a disallowed URL raises RobotsDenied.
    """

    def __init__(
        self,
        namespace: str,
        cache_root: Path = CACHE_ROOT,
        delay: float = 2.0,
        timeout: int = 30,
        max_retries: int = 4,
        respect_robots: bool = True,
    ) -> None:
        self.dir = cache_root / namespace
        self.dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.respect_robots = respect_robots
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, robotparser.RobotFileParser] = {}
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    # ---------- cache paths ----------

    def _key(self, url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]

    def paths(self, url: str) -> tuple[Path, Path]:
        """Return the stored body and metadata paths, including legacy HTML."""
        key = self._key(url)
        meta_path = self.dir / f"{key}.json"
        body_name = f"{key}.html"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            body_name = meta.get("body_file", body_name)
        return self.dir / body_name, meta_path

    def is_cached(self, url: str) -> bool:
        body, meta = self.paths(url)
        return body.exists() and meta.exists()

    # ---------- robots ----------

    def _robots_for(self, url: str) -> robotparser.RobotFileParser:
        host = urlparse(url).netloc
        if host not in self._robots:
            robots_url = f"{urlparse(url).scheme}://{host}/robots.txt"
            parser = robotparser.RobotFileParser()
            parser.set_url(robots_url)
            # Fetch through our own session rather than RobotFileParser.read(),
            # which uses urllib's default User-Agent. Demagog answers that one
            # with a 403, and the standard library reads a 403 on robots.txt as
            # "disallow everything", so every later fetch would be refused.
            try:
                response = self.session.get(robots_url, timeout=self.timeout)
            except requests.RequestException:
                # An unreachable robots.txt is treated as "no rules stated".
                parser.parse([])
            else:
                if response.status_code == 200:
                    parser.parse(response.text.splitlines())
                elif response.status_code in (401, 403):
                    parser.disallow_all = True
                else:
                    # 404 and anything else: no rules published.
                    parser.parse([])
            self._robots[host] = parser
        return self._robots[host]

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        return self._robots_for(url).can_fetch(USER_AGENT, url)

    # ---------- fetching ----------

    def _wait(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
        self._last_request[host] = time.monotonic()

    def fetch(self, url: str, force: bool = False) -> FetchResult:
        body_path, meta_path = self.paths(url)

        if not force and self.is_cached(url):
            return FetchResult(url=url, path=body_path, from_cache=True, status=None)

        if not self.allowed(url):
            raise RobotsDenied(url)

        host = urlparse(url).netloc
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            self._wait(host)
            try:
                response = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(2**attempt)
                continue

            if response.status_code >= 500 or response.status_code == 429:
                last_error = requests.HTTPError(f"HTTP {response.status_code}")
                time.sleep(2**attempt)
                continue

            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            extension, is_binary = _response_format(content_type, url)
            body_path = self.dir / f"{self._key(url)}{extension}"
            encoding = None if is_binary else (
                response.encoding or response.apparent_encoding or "utf-8"
            )
            _atomic_write(body_path, response.content)
            _atomic_write(
                meta_path,
                json.dumps(
                    {
                        "url": url,
                        "status": response.status_code,
                        # RFC 3339 with an explicit offset. Older entries in
                        # the cache are naive local time; docs/format_dokumentu.md
                        # requires converting those with the run's stated zone
                        # rather than appending a Z to a local clock reading.
                        "fetched_at": datetime.now().astimezone().isoformat(
                            timespec="seconds"
                        ),
                        "content_type": content_type,
                        "body_file": body_path.name,
                        "is_binary": is_binary,
                        "encoding": encoding,
                        "size_bytes": len(response.content),
                        "sha256": hashlib.sha256(response.content).hexdigest(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
            )
            return FetchResult(
                url=url, path=body_path, from_cache=False, status=response.status_code
            )

        raise RuntimeError(f"Failed to fetch {url}: {last_error}")

    def read(self, url: str) -> str | None:
        """Read cached text, or None if missing; binary bodies require read_bytes."""
        body_path, meta_path = self.paths(url)
        if not body_path.exists():
            return None
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists() else {}
        )
        if meta.get("is_binary", False):
            raise ValueError(f"Cached response is binary; use read_bytes(): {url}")
        encoding = meta.get("encoding") or "utf-8"
        try:
            return body_path.read_bytes().decode(encoding, errors="replace")
        except LookupError:
            # Match requests' fallback for an invalid declared charset.
            return body_path.read_bytes().decode("utf-8", errors="replace")

    def read_bytes(self, url: str) -> bytes | None:
        """Read cached response bytes without decoding or using the network."""
        body_path, _ = self.paths(url)
        return body_path.read_bytes() if body_path.exists() else None

    def _metadata_paths(self) -> list[Path]:
        return sorted(
            path for path in self.dir.glob("*.json")
            if not path.name.endswith(".body.json")
        )

    def iter_cached(self):
        """Yield (url, text) for cached text responses, skipping binary attachments.

        This is what parsers iterate over. No network access involved.
        """
        for meta_path in self._metadata_paths():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("is_binary", False):
                continue
            text = self.read(meta["url"])
            if text is not None:
                yield meta["url"], text

    def stats(self) -> dict[str, int]:
        return {
            "cached_pages": len(self._metadata_paths()),
        }
