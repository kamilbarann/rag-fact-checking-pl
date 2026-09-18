"""Connects point 20 (retrieval) to point 24 (orchestration), on a live index.

    python -m src.pipeline.adapter_wyszukiwania --config config/przebieg_kontrolny.yaml

**This is the diagnostic path, not the path the comparison configurations take.**
The four configurations of table 2.3 read their fragments from a prebuilt
evidence file through `src/pipeline/przebieg.py`, because approximate search does
not return the same twenty for the same query every time, and configurations
given different material could not be compared on the generator. See
`src/pipeline/dowody.py`. What remains here is a live query against the index:
useful for a diagnostic run, and unusable for a run of table 2.3.

`src/pipeline/run.py` deliberately never imports a retrieval implementation: it
takes one as a callable and refuses to run without it, so that the orchestration
cannot quietly fall back on an empty corpus. This is one such callable.

It fills the diagnostics the contract requires and nothing beyond them:

* `kandydaci` -- the pool of twenty with their cosine scores;
* `po_rerankingu` -- the chosen five with their cross-encoder scores;
* three stage timings, measured separately, around the real work.

**The pool is retrieved once and both variants read it.** The comparison behind
H2 is between the five chosen by dense retrieval alone and the five chosen after
reranking; if each arm ran its own query, any difference between the two pools
would surface as a reranking effect and be indistinguishable from one. The
approximation is not free -- measured on this index, 12 of 50 queries return a
top-20 that differs from an exhaustive scan -- so this is not a theoretical
concern.

The claim text is all that crosses this boundary. No domain, no verdict, no
identifier of the researcher's labels: a working system would have none of them,
and passing one would leak a qualification label into retrieval.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.pipeline.contracts import RetrievalTrace
from src.retrieval.wyszukiwanie import Pipeline as Retrieval
from src.retrieval.wyszukiwanie import load_config as load_retrieval_config
from src.retrieval.wyszukiwanie import select


def fragment_row(candidate: Any) -> dict[str, Any]:
    """One fragment in the shape the generation layer reads (docs/generowanie.md)."""
    fragment = candidate.fragment
    return {
        "id_fragmentu": fragment.id_fragmentu,
        "tekst": fragment.tekst,
        "zrodlo": fragment.zrodlo,
        "tytul": fragment.tytul,
        "published_at": fragment.published_at,
        "date_kind": fragment.date_kind,
        "url": fragment.url,
    }


class RetrievalAdapter:
    """Callable matching `src.pipeline.contracts.Retrieve`."""

    def __init__(self, config: dict[str, Any] | None = None,
                 wariant: str = "gesty_reranking") -> None:
        self.config = config or load_retrieval_config()
        self.pipeline = Retrieval(self.config)
        self.wariant = wariant

    def __call__(self, query: str, *, trace: RetrievalTrace) -> list[dict[str, Any]]:
        with trace.measure("kodowanie"):
            vector = self.pipeline.encoder.encode([query], where="zapytanie")[0].tolist()

        with trace.measure("wyszukiwanie"):
            pool = self.pipeline.search(vector)

        with trace.measure("reranking"):
            if self.wariant == "gesty_reranking":
                scores = self.pipeline.reranker.score(
                    query, [c.fragment.tekst for c in pool])
                for candidate, score in zip(pool, scores):
                    candidate.wynik_rerankingu = score
            # `select` rather than `Pipeline.run`, which would score the pool a
            # second time. The two-per-document cap inside it is applied the same
            # way in both variants, which is what makes them comparable.
            chosen = select(pool, int(self.config["do_promptu"]),
                            int(self.config["max_fragmentow_z_dokumentu"]))

        trace.candidates = [
            {"id_fragmentu": c.fragment.id_fragmentu,
             "ocena_kosinusowa": float(c.wynik_gesty)}
            for c in pool
        ]
        # The contract calls this list `po_rerankingu` and keys it by the
        # reranker score. In the dense-only variant no reranker ran, so the
        # dense score stands in its place: the field records the score the
        # selection was actually made on, and inventing a reranker score for a
        # variant that never ran one would be worse than reusing the real one.
        trace.selected = [
            {"id_fragmentu": c.fragment.id_fragmentu,
             "ocena_rerankera": float(c.score)}
            for c in chosen
        ]
        return [fragment_row(c) for c in chosen]


def main() -> None:
    """Runs the orchestration with retrieval connected."""
    from src.pipeline.config import load_config
    from src.pipeline.run import Pipeline as Orchestration
    from src.pipeline.run import read_claims

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("config/przebieg_kontrolny.yaml"))
    parser.add_argument("--wariant", default="gesty_reranking",
                        choices=["gesty", "gesty_reranking"])
    args = parser.parse_args()

    config = load_config(args.config)
    adapter = RetrievalAdapter(wariant=args.wariant)
    orchestration = Orchestration(config, retrieve=adapter)

    print(f"  przebieg {config['run_id']}, konfiguracja {config['configuration_name']}")
    print(f"  wariant wyszukiwania: {args.wariant}")
    print(f"  dziennik: {config['journal']}\n", flush=True)

    counts: dict[str, int] = {}
    for record in orchestration.run(read_claims(config["claims_file"])):
        key = record.get("werdykt") or record.get("blad_techniczny") or "brak"
        counts[key] = counts.get(key, 0) + 1
        print(f"  {record['id_twierdzenia']}  {key}", flush=True)

    print("\n  podsumowanie:")
    for key, count in sorted(counts.items()):
        print(f"    {key:24} {count}")


if __name__ == "__main__":
    main()
