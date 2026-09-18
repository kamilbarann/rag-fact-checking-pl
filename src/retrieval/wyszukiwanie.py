"""Dense retrieval, cross-encoder reranking and the selection of five fragments.

    python -m src.retrieval.wyszukiwanie --twierdzen 5 --wariant oba

Pipeline of section 2.3.3 to 2.3.4, with the parameters fixed in the study protocol:
a pool of 20 candidates from dense search over bge-m3, reranked by
BAAI/bge-reranker-v2-m3 with a maximum pair length of 1024 tokens, and five
fragments passed on, with at most two from any one source document.

Two things about this module are load-bearing and are not options.

**No filtering by the claim's domain**, at any stage: not when choosing the
collection, not on the vector query, not when selecting the five. The domain is
a label the researcher assigns during qualification; a working system receiving
a claim from a user would not have it. Using it would leak the qualification
label into retrieval and inflate every metric that follows.

**The two-per-document cap applies identically in both compared variants.**
The comparison is between dense retrieval alone and dense retrieval followed by
reranking, so any difference between them has to come from the reranker. A cap
applied to one arm and not the other would show up as a reranking effect and
would be indistinguishable from one.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from qdrant_client import QdrantClient, models
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.corpus.fragmenty import Fragment, header
from src.index.buduj import QDRANT_PATH, Encoder

CONFIG_PATH = Path("config/wyszukiwanie.yaml")


@dataclass
class Candidate:
    fragment: Fragment
    wynik_gesty: float
    wynik_rerankingu: float | None = None

    @property
    def score(self) -> float:
        return self.wynik_gesty if self.wynik_rerankingu is None else self.wynik_rerankingu


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def to_fragment(payload: dict[str, Any]) -> Fragment:
    return Fragment(**{k: payload[k] for k in Fragment.__dataclass_fields__ if k in payload})


class Reranker:
    """Cross-encoder over (claim, fragment) pairs, truncated to 1024 tokens.

    The limit is on the pair, not on the fragment: a long fragment paired with a
    long claim is cut from the fragment end, which is where the model expects the
    truncation and where the least of the claim is lost.
    """

    def __init__(self, name: str, device: str, max_length: int, batch: int) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, dtype=torch.float32
        ).to(device).eval()
        self.device = device
        self.max_length = max_length
        self.batch = batch

    def score(self, claim: str, fragments: list[str]) -> list[float]:
        out: list[float] = []
        with torch.no_grad():
            for index in range(0, len(fragments), self.batch):
                chunk = fragments[index:index + self.batch]
                inputs = self.tokenizer(
                    [claim] * len(chunk), chunk, padding=True, truncation="only_second",
                    max_length=self.max_length, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**inputs).logits.view(-1).float()
                out.extend(logits.cpu().tolist())
        return out


def select(candidates: list[Candidate], count: int, per_document: int) -> list[Candidate]:
    """The best `count` fragments, at most `per_document` from one document.

    Applied the same way whether or not the candidates were reranked, so the
    two variants differ only in the ordering they were given.
    """
    chosen: list[Candidate] = []
    used: dict[str, int] = {}
    for candidate in sorted(candidates, key=lambda c: -c.score):
        document = candidate.fragment.id_dokumentu
        if used.get(document, 0) >= per_document:
            continue
        chosen.append(candidate)
        used[document] = used.get(document, 0) + 1
        if len(chosen) == count:
            break
    return chosen


class Pipeline:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.encoder = Encoder(device=config["urzadzenie"], batch=4)
        # A server when one is configured, the local file otherwise. They are not
        # interchangeable: the local client ignores SearchParams and answers by
        # exact brute force, so it never uses the HNSW index that section 3.4
        # describes. The evaluation run goes to a server.
        server = config.get("serwer")
        self.client = QdrantClient(url=server) if server else QdrantClient(path=str(QDRANT_PATH))
        self.na_serwerze = bool(server)
        self.collection = config["kolekcja"]
        self.hnsw_ef = config.get("hnsw_ef")
        self._reranker: Reranker | None = None

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            spec = self.config["reranking"]
            self._reranker = Reranker(spec["model"], self.config["urzadzenie"],
                                      int(spec["max_dlugosc_pary"]), int(spec["partia"]))
        return self._reranker

    def search(self, vector: list[float]) -> list[Candidate]:
        """The dense pool for an already encoded query.

        Split from `candidates` so encoding and searching can be timed apart:
        section 2.4 reports the stages separately, and they differ by two orders
        of magnitude here.

        No filter is passed, at any stage: see the module docstring.
        """
        params = (models.SearchParams(hnsw_ef=int(self.hnsw_ef))
                  if self.na_serwerze and self.hnsw_ef else None)
        points = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=int(self.config["pula_kandydatow"]),
            search_params=params,
        ).points
        return [Candidate(to_fragment(p.payload), float(p.score)) for p in points]

    def candidates(self, claim: str) -> list[Candidate]:
        vector = self.encoder.encode([claim], where="zapytanie")[0].tolist()
        return self.search(vector)

    def run(self, claim: str, variant: str,
            pool: list[Candidate] | None = None) -> list[Candidate]:
        """The five fragments of one variant, optionally over a pool given to it.

        Both compared variants must see the SAME pool. Retrieving it twice would
        usually give the same twenty fragments, but approximate search is not
        obliged to, and any difference between the pools would surface as a
        reranking effect and be indistinguishable from one. The orchestration
        therefore fetches the pool once and hands it to both arms.
        """
        pool = [Candidate(c.fragment, c.wynik_gesty) for c in pool] if pool else self.candidates(claim)
        if variant == "gesty_reranking":
            scores = self.reranker.score(claim, [c.fragment.tekst for c in pool])
            for candidate, score in zip(pool, scores):
                candidate.wynik_rerankingu = score
        return select(pool, int(self.config["do_promptu"]),
                      int(self.config["max_fragmentow_z_dokumentu"]))


def claims(path: Path, count: int) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [(r["id_twierdzenia"], r["tekst_twierdzenia"]) for r in rows[:count]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--twierdzen", type=int, default=5)
    parser.add_argument("--wariant", default="oba",
                        choices=["gesty", "gesty_reranking", "oba"])
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = Pipeline(config)
    variants = ["gesty", "gesty_reranking"] if args.wariant == "oba" else [args.wariant]

    for claim_id, text in claims(Path(config["twierdzenia"]), args.twierdzen):
        print("\n" + "=" * 78)
        print(f"TWIERDZENIE {claim_id}\n{text}")
        print("=" * 78)
        pool = pipeline.candidates(text)
        for variant in variants:
            print(f"\n  --- wariant: {variant} ---")
            for rank, candidate in enumerate(pipeline.run(text, variant, pool), 1):
                fragment = candidate.fragment
                score = (f"reranking {candidate.wynik_rerankingu:+.3f}"
                         if candidate.wynik_rerankingu is not None
                         else f"gesty {candidate.wynik_gesty:.4f}")
                print(f"\n  [{rank}] {score}   {fragment.id_fragmentu}"
                      f"   {fragment.tokenow} tok.")
                for line in header(fragment).splitlines():
                    print(f"      {line}")
                body = " ".join(fragment.tekst.split())
                print(f"      {body[:260]}{'...' if len(body) > 260 else ''}")


if __name__ == "__main__":
    main()
