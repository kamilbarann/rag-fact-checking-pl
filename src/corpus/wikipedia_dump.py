"""Streams the Wikimedia dump of the Polish Wikipedia straight to disk.

    python -m src.corpus.wikipedia_dump            # download, resuming if interrupted
    python -m src.corpus.wikipedia_dump --status   # progress of a running download

This is the one place in the project that reaches the network outside
`src/common/http.py`, and the deviation is recorded in docs/decyzje.md. The
cache layer holds a whole response in memory and writes it as one blob, which
is right for pages of tens of kilobytes and wrong for an archive of 2.5 GiB:
the archive would have to fit in RAM, an interrupted transfer would restart
from zero, and the file would be stored under a hash-named cache key rather
than under a name carrying the dump date. Nothing else changes. The politeness
rules stay: the same User-Agent, one request, no parallel connections.

Only the archive body bypasses the cache. The small metadata files, the RSS
pointer naming the dated dump and the checksum list, go through the cache like
any other page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
import yaml

from src.common.http import USER_AGENT, CachedFetcher

CONFIG_PATH = Path("config/wikipedia.yaml")

# The cache namespace for the dump's own metadata files, kept apart from the
# namespaces of the page crawlers.
META_NAMESPACE = "wikipedia-meta"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_dump_date(base: str, name: str, fetcher: CachedFetcher) -> str:
    """Read which dated dump `latest` currently points to.

    The dated address is what gets downloaded. `latest` is a moving target: a
    new dump published mid-transfer would leave a file half from one dump and
    half from the next, and section 3.2.1 requires one explicit dump date
    shared by every article.
    """
    url = f"{base}/latest/plwiki-latest-{name}-rss.xml"
    fetcher.fetch(url)
    body = fetcher.read(url) or ""
    dates = re.findall(rf"plwiki-(\d{{8}})-{re.escape(name)}", body)
    if not dates:
        dates = re.findall(r"/plwiki/(\d{8})", body)
    if not dates:
        raise RuntimeError(f"nie udalo sie odczytac daty zrzutu z {url}")
    return dates[0]


def expected_sha1(base: str, date: str, file_name: str, fetcher: CachedFetcher) -> str | None:
    """The dump's own sha1 for this file, or None when the list is unavailable."""
    url = f"{base}/{date}/plwiki-{date}-sha1sums.txt"
    try:
        fetcher.fetch(url)
    except Exception:
        return None
    for line in (fetcher.read(url) or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == file_name:
            return parts[0]
    return None


def _state_path(target: Path) -> Path:
    return target.with_suffix(target.suffix + ".state.json")


def _write_state(target: Path, state: dict[str, Any]) -> None:
    _state_path(target).write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def download(config: dict[str, Any] | None = None) -> Path:
    config = config or load_config()
    spec = config["zrzut"]
    base, name = spec["baza"], spec["plik"]

    fetcher = CachedFetcher(META_NAMESPACE, delay=1.0)
    date = resolve_dump_date(base, name, fetcher)

    file_name = f"plwiki-{date}-{name}"
    url = f"{base}/{date}/{file_name}"
    directory = Path(spec["katalog"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / file_name
    partial = target.with_suffix(target.suffix + ".part")

    if target.exists():
        print(f"zrzut juz pobrany: {target}")
        return target

    sha1 = expected_sha1(base, date, file_name, fetcher) if spec.get("weryfikuj_sume") else None

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    total = int(session.head(url, allow_redirects=True).headers.get("Content-Length", 0))
    chunk = int(spec["kawalek_bajtow"])
    started = time.time()

    for attempt in range(int(spec["ponowienia"])):
        done = partial.stat().st_size if partial.exists() else 0
        if total and done >= total:
            break

        # Resume from where the interrupted transfer stopped rather than
        # re-fetching 2.5 GiB. The server advertises Accept-Ranges: bytes.
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=60) as response:
                if done and response.status_code != 206:
                    # The server ignored the range; start over rather than
                    # appending a full body onto a partial one.
                    partial.unlink(missing_ok=True)
                    done = 0
                response.raise_for_status()
                last_report = time.time()
                with partial.open("ab" if done else "wb") as handle:
                    for block in response.iter_content(chunk_size=chunk):
                        handle.write(block)
                        done += len(block)
                        if time.time() - last_report >= 10:
                            _write_state(target, {
                                "url": url,
                                "data_zrzutu": date,
                                "pobrano_bajtow": done,
                                "rozmiar_bajtow": total,
                                "postep": round(done / total, 4) if total else None,
                                "sekundy": round(time.time() - started),
                                "stan": "pobieranie",
                            })
                            last_report = time.time()
            break
        except requests.RequestException as error:
            wait = min(60, 2**attempt)
            print(f"zerwane polaczenie po {done} B: {error}; ponowienie za {wait} s")
            time.sleep(wait)
    else:
        raise RuntimeError(f"nie udalo sie pobrac {url}")

    digest = hashlib.sha1()
    with partial.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    checksum = digest.hexdigest()

    if sha1 and checksum != sha1:
        # The partial file stays on disk: it is evidence, and deleting it would
        # also throw away the bytes that a resumed transfer could still reuse.
        raise RuntimeError(
            f"suma kontrolna sie nie zgadza: oczekiwano {sha1}, otrzymano {checksum}"
        )

    partial.rename(target)
    _write_state(target, {
        "url": url,
        "data_zrzutu": date,
        "plik": str(target),
        "rozmiar_bajtow": target.stat().st_size,
        "sha1": checksum,
        "sha1_zrodlowa": sha1,
        "suma_zgodna": bool(sha1) and checksum == sha1,
        # RFC 3339 with an explicit offset. docs/format_dokumentu.md forbids
        # turning a naive local timestamp into UTC by appending a Z.
        "pobrano": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sekundy": round(time.time() - started),
        "stan": "gotowe",
    })
    print(f"gotowe: {target} ({target.stat().st_size} B), sha1 {checksum}")
    return target


def dump_path(config: dict[str, Any] | None = None) -> Path:
    """The downloaded dump, for the parsing stages. Never touches the network."""
    config = config or load_config()
    spec = config["zrzut"]
    candidates = sorted(Path(spec["katalog"]).glob(f"plwiki-*-{spec['plik']}"))
    if not candidates:
        raise SystemExit(f"brak zrzutu w {spec['katalog']}, uruchom wikipedia_dump")
    return candidates[-1]


def status(config: dict[str, Any] | None = None) -> None:
    config = config or load_config()
    directory = Path(config["zrzut"]["katalog"])
    states = sorted(directory.glob("*.state.json"))
    if not states:
        print("brak sladu pobierania")
        return
    for path in states:
        state = json.loads(path.read_text(encoding="utf-8"))
        done = state.get("pobrano_bajtow") or state.get("rozmiar_bajtow") or 0
        total = state.get("rozmiar_bajtow") or 0
        share = f"{done/total:.1%}" if total else "?"
        print(f"  {state.get('stan'):12} {done/2**30:6.2f} / {total/2**30:.2f} GiB  {share}"
              f"   {state.get('sekundy', 0)/60:.0f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="postep pobierania")
    args = parser.parse_args()
    if args.status:
        status()
    else:
        download()


if __name__ == "__main__":
    main()
