"""Checks approximate search against a full scan of the collection (spec 3.2.2).

    python -m src.index.kontrola --zapytan 50

Qdrant answers with an approximate nearest-neighbour search. The thesis reports
how much that approximation costs, so this measures it directly: the same
queries are run twice, once through the index and once as an exact scan of the
whole collection, and the overlap of the returned sets is reported.

**This must run against a Qdrant server, never against the local client.** The
local client answers every query by exact brute force and ignores `SearchParams`
entirely -- `idf` is the only field it acts on. Run there, the measurement
compares exact search with exact search and returns perfect agreement as a
tautology, which is exactly what happened the first time it was run here. The
tool therefore refuses a local path and takes a URL.

Run after the collection is loaded and its status has gone green. On a yellow
collection part of the index is still being built and the comparison would
describe a state that never serves a query.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from qdrant_client import QdrantClient, models

from src.index.buduj import QDRANT_PATH, Encoder

PILOT = Path("data/pilot/klasyfikacja_1200.csv")


def queries(path: Path, count: int) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # Evenly spaced rather than the first N, so the sample is not one corner of
    # the draw order.
    step = max(1, len(rows) // count)
    picked = rows[::step][:count]
    return [(r["id_twierdzenia"], r["tekst_twierdzenia"]) for r in picked]


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/indeks.yaml"))
    parser.add_argument("--kolekcja", default=None)
    parser.add_argument("--serwer", default=None)
    parser.add_argument("--zapytan", type=int, default=50)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--urzadzenie", default="mps")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    collection = args.kolekcja or config["kolekcja"]
    url = args.serwer or config["serwer"]
    ef = int(config["wyszukiwanie"]["hnsw_ef"])

    encoder = Encoder(device=args.urzadzenie, batch=8)
    client = QdrantClient(url=url)
    info = client.get_collection(collection)
    if str(info.status) != "green" and getattr(info.status, "value", "") != "green":
        raise SystemExit(f"kolekcja ma status {info.status}, nie green; indeks jeszcze "
                         f"sie buduje i pomiar opisalby stan, ktory nikogo nie obsluguje")
    total = client.count(collection, exact=True).count
    sample = queries(PILOT, args.zapytan)
    print(f"  serwer {url}, kolekcja {collection}: {total} punktow")
    print(f"  hnsw: {info.config.hnsw_config}")
    print(f"  hnsw_ef przy wyszukiwaniu: {ef}, zapytan: {len(sample)}, "
          f"top {args.top}\n", flush=True)

    overlaps: list[float] = []
    first_differs = 0
    for claim_id, text in sample:
        vector = encoder.encode([text], where="zapytanie")[0].tolist()
        approximate = client.query_points(
            collection_name=collection, query=vector, limit=args.top,
            search_params=models.SearchParams(hnsw_ef=ef),
        ).points
        exact = client.query_points(
            collection_name=collection, query=vector, limit=args.top,
            search_params=models.SearchParams(exact=True),
        ).points
        ids_a = [point.id for point in approximate]
        ids_e = [point.id for point in exact]
        overlap = len(set(ids_a) & set(ids_e)) / max(1, len(ids_e))
        overlaps.append(overlap)
        if ids_a[:1] != ids_e[:1]:
            first_differs += 1

    print(f"  pokrycie top-{args.top} wobec pelnego przegladu:")
    print(f"     srednie   {statistics.mean(overlaps):.4f}")
    print(f"     mediana   {statistics.median(overlaps):.4f}")
    print(f"     minimum   {min(overlaps):.4f}")
    print(f"     zapytan z pelnym pokryciem: "
          f"{sum(1 for o in overlaps if o == 1.0)}/{len(overlaps)}")
    print(f"     zapytan z innym pierwszym trafieniem: {first_differs}/{len(overlaps)}")


if __name__ == "__main__":
    main()
