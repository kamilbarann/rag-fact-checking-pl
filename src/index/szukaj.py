"""Runs claims against the index and prints what comes back (spec 3.4.1).

    python -m src.index.szukaj --kolekcja przekroj --ile 5

Retrieval is never narrowed by the claim's domain. The domain is a label the
researcher assigns during qualification; a working system receiving a claim from
a user would not have it, so filtering on it would leak the label and inflate
every metric.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from qdrant_client import QdrantClient

from src.corpus.fragmenty import Fragment, header
from src.index.buduj import QDRANT_PATH, Encoder

PILOT = Path("data/pilot/probka_30.csv")


def claims(path: Path, count: int) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [(r["id_twierdzenia"], r["tekst_twierdzenia"]) for r in rows[:count]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kolekcja", default="przekroj")
    parser.add_argument("--ile", type=int, default=5)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--urzadzenie", default="mps")
    args = parser.parse_args()

    encoder = Encoder(device=args.urzadzenie, batch=4)
    client = QdrantClient(path=str(QDRANT_PATH))

    for claim_id, text in claims(PILOT, args.ile):
        vector = encoder.encode([text], where="zapytanie")[0]
        hits = client.query_points(
            collection_name=args.kolekcja, query=vector.tolist(), limit=args.top,
        ).points
        print("\n" + "=" * 78)
        print(f"TWIERDZENIE {claim_id}")
        print(text)
        print("=" * 78)
        for rank, hit in enumerate(hits, 1):
            payload = hit.payload
            fragment = Fragment(
                id_fragmentu=payload["id_fragmentu"], id_dokumentu=payload["id_dokumentu"],
                pozycja=payload["pozycja"], tekst=payload["tekst"],
                tokenow=payload["tokenow"], naglowek_sekcji=payload["naglowek_sekcji"],
                tytul=payload["tytul"], url=payload["url"], zrodlo=payload["zrodlo"],
                published_at=payload["published_at"], domeny=payload["domeny"],
                warstwa=payload["warstwa"],
            )
            print(f"\n  [{rank}] podobienstwo {hit.score:.4f}   {fragment.id_fragmentu}"
                  f"   {fragment.tokenow} tokenow"
                  f"   sekcja: {fragment.naglowek_sekcji or '(wstep)'}")
            for line in header(fragment).splitlines():
                print(f"      {line}")
            body = " ".join(fragment.tekst.split())
            print(f"      ---")
            print(f"      {body[:420]}{'...' if len(body) > 420 else ''}")


if __name__ == "__main__":
    main()
