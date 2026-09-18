"""Exports the built collection so it can be moved without re-encoding it.

    python -m src.index.eksport --kolekcja korpus --katalog data/index/eksport

Encoding the corpus took hours on this machine, so moving the index to a rented
GPU must not mean computing it again. This writes the collection as two files
that travel well and load into any Qdrant, local or server:

* `wektory.npy` -- float32, shape (N, 1024), in point-id order;
* `ladunki.jsonl.gz` -- one payload per line, same order.

Vectors are exported at the precision they were stored in. Casting to float16
would halve the upload and change every vector, and the point of exporting
rather than re-encoding is that the vectors on the GPU are the ones that were
measured here.

**The local Qdrant file itself is deliberately not what travels.** Local mode
keeps a `storage.sqlite` whose format the Qdrant server does not read, and the
server is what the notebook runs, for a reason recorded in docs/decyzje.md:
local mode answers every query by exact brute force and ignores `SearchParams`
entirely, so no approximation measurement is possible against it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from src.index.buduj import DIMENSIONS, QDRANT_PATH

BATCH = 2000

# Upserts go over HTTP as JSON, and the server caps a request at 32 MB. A 1024
# dimensional vector serialises to roughly 23 kB of JSON text, so 2000 points
# make about 47 MB and the server refuses the request. 500 leaves ample room.
UPSERT_BATCH = 500


def read_points(client: QdrantClient, collection: str, batch: int = BATCH):
    """Every point, with its vector, in ascending id order.

    Scrolled rather than searched: a scroll walks the collection exactly once and
    returns each point once, which a nearest-neighbour query cannot promise.
    """
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection, limit=batch, offset=offset,
            with_payload=True, with_vectors=True,
        )
        if not points:
            return
        yield from points
        if offset is None:
            return


def export(collection: str, out_dir: Path, path: Path = QDRANT_PATH) -> dict[str, Any]:
    client = QdrantClient(path=str(path))
    total = client.count(collection).count
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors = np.zeros((total, DIMENSIONS), dtype=np.float32)
    ids: list[int] = []
    digest = hashlib.sha256()
    payload_path = out_dir / "ladunki.jsonl.gz"

    written = 0
    with gzip.open(payload_path, "wt", encoding="utf-8") as handle:
        for point in read_points(client, collection):
            vector = np.asarray(point.vector, dtype=np.float32)
            if vector.shape != (DIMENSIONS,):
                raise SystemExit(f"punkt {point.id} ma wymiar {vector.shape}, "
                                 f"oczekiwano ({DIMENSIONS},)")
            vectors[written] = vector
            ids.append(int(point.id))
            line = json.dumps(point.payload, ensure_ascii=False)
            digest.update(line.encode("utf-8"))
            handle.write(line + "\n")
            written += 1
            if written % 20000 == 0:
                print(f"    {written}/{total}", flush=True)

    if written != total:
        raise SystemExit(f"przewinieto {written} punktow, kolekcja liczy {total}")
    if ids != sorted(ids):
        raise SystemExit("punkty nie sa w rosnacej kolejnosci identyfikatorow")

    np.save(out_dir / "wektory.npy", vectors)
    norms = np.linalg.norm(vectors, axis=1)
    manifest = {
        "kolekcja": collection,
        "punktow": total,
        "wymiar": DIMENSIONS,
        "typ": str(vectors.dtype),
        "id_min": ids[0],
        "id_max": ids[-1],
        "id_ciagle": ids == list(range(ids[0], ids[0] + total)),
        "norma_min": float(norms.min()),
        "norma_max": float(norms.max()),
        "suma_ladunkow_sha256": digest.hexdigest(),
        "wektory_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def index_config(path: Path = Path("config/indeks.yaml")) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load(client: QdrantClient, collection: str, out_dir: Path,
         batch: int = UPSERT_BATCH, recreate: bool = True,
         hnsw: dict[str, Any] | None = None) -> int:
    """Upserts the exported collection into any Qdrant, local or server.

    Used by the Colab notebook. Checks the manifest against what it reads, so a
    truncated upload fails here instead of quietly producing a smaller index that
    every later metric would be computed on.
    """
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(out_dir / "wektory.npy")
    if vectors.shape != (manifest["punktow"], manifest["wymiar"]):
        raise SystemExit(f"wektory maja ksztalt {vectors.shape}, manifest mowi "
                         f"({manifest['punktow']}, {manifest['wymiar']})")
    if hashlib.sha256(vectors.tobytes()).hexdigest() != manifest["wektory_sha256"]:
        raise SystemExit("suma kontrolna wektorow sie nie zgadza; plik jest niepelny")

    if recreate and client.collection_exists(collection):
        client.delete_collection(collection)
    if not client.collection_exists(collection):
        # HNSW parameters come from the configuration, never from defaults left
        # implicit: the thesis states them in section 3.2.2, and two collections
        # differing in `m` or `ef_construct` are two different search engines.
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=manifest["wymiar"],
                                               distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(**hnsw) if hnsw else None,
        )

    first = manifest["id_min"]
    points: list[models.PointStruct] = []
    written = 0
    with gzip.open(out_dir / "ladunki.jsonl.gz", "rt", encoding="utf-8") as handle:
        for position, line in enumerate(handle):
            points.append(models.PointStruct(
                id=first + position,
                vector=vectors[position].tolist(),
                payload=json.loads(line),
            ))
            if len(points) >= batch:
                client.upsert(collection_name=collection, points=points)
                written += len(points)
                points = []
                print(f"    {written}/{manifest['punktow']}", flush=True)
    if points:
        client.upsert(collection_name=collection, points=points)
        written += len(points)

    if written != manifest["punktow"]:
        raise SystemExit(f"wgrano {written} punktow, manifest mowi {manifest['punktow']}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kolekcja", default=None)
    parser.add_argument("--katalog", type=Path, default=Path("data/index/eksport"))
    parser.add_argument("--wczytaj", action="store_true",
                        help="wczytuje eksport do serwera zamiast eksportowac")
    parser.add_argument("--serwer", default=None)
    args = parser.parse_args()

    config = index_config()
    collection = args.kolekcja or config["kolekcja"]

    if args.wczytaj:
        url = args.serwer or config["serwer"]
        print(f"  wczytywanie {args.katalog} do {url}, kolekcja {collection}\n", flush=True)
        client = QdrantClient(url=url)
        written = load(client, collection, args.katalog, hnsw=config["hnsw"])
        info = client.get_collection(collection)
        print(f"\n  wgranych punktow:      {written}")
        print(f"  kolekcja liczy:        {client.count(collection, exact=True).count}")
        print(f"  status:                {info.status}")
        print(f"  hnsw:                  {info.config.hnsw_config}")
        return

    print(f"  eksport kolekcji {collection} do {args.katalog}\n", flush=True)
    manifest = export(collection, args.katalog)
    for key, value in manifest.items():
        print(f"  {key:24} {value}")
    total_bytes = sum(p.stat().st_size for p in args.katalog.iterdir())
    print(f"\n  razem na dysku: {total_bytes / 1048576:.0f} MB")


if __name__ == "__main__":
    main()
