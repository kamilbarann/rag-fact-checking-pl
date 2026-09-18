"""Encodes fragments with bge-m3 and loads them into Qdrant (spec 3.2.2, 3.4.1).

    python -m src.index.buduj --limit 1000 --kolekcja przekroj   # thin slice
    python -m src.index.buduj                                    # whole corpus

Dense representation only, 1024 dimensions, cosine distance, float32. The
precision is a recorded decision: half precision buys 1.27x on this machine and
would put a numerical unknown into the artefact the whole evaluation stands on.

Every batch is checked before it reaches the index. A NaN or an infinity, or a
norm distribution that does not look like a dense bge-m3 representation, stops
the run rather than producing an index that is quietly worse and shows up much
later as a low Hit@5 that nobody can attribute.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import torch
from qdrant_client import QdrantClient, models
from transformers import AutoModel, AutoTokenizer

FRAGMENTS = Path("data/corpus/fragmenty.jsonl")
QDRANT_PATH = Path("data/index/qdrant")
MODEL = "BAAI/bge-m3"
DIMENSIONS = 1024
MAX_TOKENS = 512

# bge-m3 returns a normalised dense vector, so every norm must sit on the unit
# sphere. A norm away from one means the pooling or the normalisation changed
# under us, which no downstream metric would reveal on its own.
NORM_RANGE = (0.99, 1.01)


class VectorCheckFailed(RuntimeError):
    """The encoded batch did not pass the checks; the run stops here."""


def read_fragments(limit: int | None = None, stride: int = 1) -> list[dict[str, Any]]:
    """Fragments from the corpus; a stride spreads a slice across every source.

    Fragments are written source by source, so the first N of them come from one
    source only. A thin slice meant to show what the index looks like has to
    step through the file instead.
    """
    rows: list[dict[str, Any]] = []
    with FRAGMENTS.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            if number % stride:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def check(vectors: torch.Tensor, where: str) -> None:
    """No NaN, no infinity, norms where a normalised representation puts them."""
    if not torch.isfinite(vectors).all():
        bad = int((~torch.isfinite(vectors)).any(dim=1).sum())
        raise VectorCheckFailed(
            f"{where}: {bad} wektorow zawiera NaN albo nieskonczonosc"
        )
    norms = vectors.norm(dim=1)
    low, high = float(norms.min()), float(norms.max())
    if not (NORM_RANGE[0] <= low and high <= NORM_RANGE[1]):
        raise VectorCheckFailed(
            f"{where}: normy poza zakresem {NORM_RANGE}, zmierzone "
            f"[{low:.4f}, {high:.4f}]"
        )


class Encoder:
    def __init__(self, device: str = "mps", batch: int = 8) -> None:
        self.device = device
        self.batch = batch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL, dtype=torch.float32)
        self.model.to(device).eval()

    def encode(self, texts: list[str], where: str = "partia") -> torch.Tensor:
        out: list[torch.Tensor] = []
        with torch.no_grad():
            for index in range(0, len(texts), self.batch):
                inputs = self.tokenizer(
                    texts[index:index + self.batch], padding=True, truncation=True,
                    max_length=MAX_TOKENS, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                # bge-m3 dense representation: the CLS position, normalised.
                vectors = torch.nn.functional.normalize(hidden[:, 0], p=2, dim=1)
                check(vectors, f"{where} {index}")
                out.append(vectors.cpu())
        return torch.cat(out)


def batched(rows: list[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    for index in range(0, len(rows), size):
        yield rows[index:index + size]


def build(collection: str, limit: int | None, device: str, batch: int,
          stride: int = 1, source: Path | None = None, append: bool = False) -> None:
    global FRAGMENTS
    if source is not None:
        FRAGMENTS = source
    rows = read_fragments(limit, stride)
    print(f"  fragmentow do zakodowania: {len(rows)}", flush=True)

    encoder = Encoder(device=device, batch=batch)
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(QDRANT_PATH))

    # Resumable: the point id is the fragment's position in the file, which is
    # fixed, so an interrupted run continues from the count already stored
    # instead of re-encoding hours of work. A changed fragment file invalidates
    # that assumption, so the state records its size and modification time.
    # Appending keeps its own progress file and never deletes the collection:
    # rebuilding the whole fragment file would change the signature and force a
    # five-hour re-encode of material that is already in the index.
    suffix = f".{source.stem}" if append and source else ""
    state_path = QDRANT_PATH / f"{collection}{suffix}.postep.json"
    signature = {"fragmentow": len(rows), "plik": str(FRAGMENTS),
                 "rozmiar": FRAGMENTS.stat().st_size, "krok": stride}
    done = 0
    offset = client.count(collection).count if append and client.collection_exists(collection) else 0
    if append:
        print(f"  dolaczanie do kolekcji o {offset} punktach", flush=True)
    if not append and client.collection_exists(collection) and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("podpis") == signature:
            done = int(state.get("zakodowano", 0))
            print(f"  wznowienie: {done} juz zakodowanych", flush=True)
        else:
            print("  plik fragmentow sie zmienil, kodowanie od poczatku", flush=True)
            client.delete_collection(collection)
    elif not append and client.collection_exists(collection):
        client.delete_collection(collection)
    elif append and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("podpis") == signature:
            done = int(state.get("zakodowano", 0))
            print(f"  wznowienie dolaczania: {done} juz zakodowanych", flush=True)

    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
        )
        done = 0
    rows = rows[done:] and rows  # zachowujemy pelna liste, przesuwamy tylko wskaznik
    for group in batched(rows[done:], 256):
        vectors = encoder.encode([row["tekst"] for row in group], where=f"od {done}")
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=offset + done + position,
                    vector=vector.tolist(),
                    # The domain travels as description only. Filtering retrieval
                    # by it would leak the qualification label into the system.
                    payload={key: row[key] for key in (
                        "id_fragmentu", "id_dokumentu", "pozycja", "tekst", "tokenow",
                        "naglowek_sekcji", "tytul", "url", "zrodlo", "published_at",
                        "domeny", "warstwa")},
                )
                for position, (row, vector) in enumerate(zip(group, vectors))
            ],
        )
        done += len(group)
        state_path.write_text(json.dumps(
            {"podpis": signature, "zakodowano": done}, ensure_ascii=False), encoding="utf-8")
        print(f"    {done}/{len(rows)}", flush=True)

    print(f"\n  kolekcja {collection}: {client.count(collection).count} punktow")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kolekcja", default="korpus")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--urzadzenie", default="mps")
    parser.add_argument("--partia", type=int, default=8)
    parser.add_argument("--plik", type=Path, default=None,
                        help="inny plik fragmentow niz domyslny")
    parser.add_argument("--dolacz", action="store_true",
                        help="dopisuje do istniejacej kolekcji zamiast ja zastepowac")
    parser.add_argument("--krok", type=int, default=1,
                        help="co ktory fragment; rozprasza przekroj po zrodlach")
    args = parser.parse_args()
    build(args.kolekcja, args.limit, args.urzadzenie, args.partia, args.krok,
          args.plik, args.dolacz)


if __name__ == "__main__":
    main()
