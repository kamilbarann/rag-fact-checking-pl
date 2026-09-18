"""Retrieval once per claim, into one file that every configuration reads.

    uv run python -m src.pipeline.dowody --config config/dowody.yaml

**Why the evidence is a file and not something each run fetches for itself.**
Approximate search is not a formality on this collection: measured on the Qdrant
server with the HNSW index, 12 of 50 queries return a top-20 that differs from an
exhaustive scan, and coverage falls as low as 0.800 (docs/rejestr.md). Two runs
of the same claim can therefore be handed different evidence for no reason that
has anything to do with the model. The four configurations of table 2.3 exist to
attribute differences to the generator; if each fetched its own pool, a
difference in the material would arrive looking exactly like a difference
between models, and nothing downstream could separate them. The runs also happen
on different machines -- Bielik on a rented GPU, the OpenAI configurations
wherever they are launched -- and the query encoder is not guaranteed
bit-identical across hardware.

So the pool of twenty is retrieved once, scored twice, and written here. The
configurations read this file and **never open the index**. The two no-retrieval
configurations simply do not use it.

**Both compared selections come out of one pool.** The dense five follow from
ordering the twenty by `ocena_kosinusowa`, the reranked five from
`ocena_rerankera`, and the two-per-document cap applies identically to both.
That is the H2 comparison, and it is why all twenty carry both scores rather
than only the five that won. A reader recomputes the selection and checks it
against the stored one, so a drifting selection rule fails loudly instead of
quietly changing what the models were shown.

**The timings recorded here belong to this file, not to a run that replays it.**
Replaying costs microseconds where retrieval cost hundreds of milliseconds, so
replay timings must never be quoted as pipeline latency. They are kept per claim
so that section 3.4 and H3 have real retrieval numbers to cite, and H3 keeps its
own run against a live index.

The claim text is all that crosses this boundary: no domain, no verdict, no
qualification label. A working system would have none of them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

from src.pipeline.config import WARIANTY
from src.pipeline.contracts import RetrievalContractError, RetrievalTrace, normalize_query

SCHEMA_VERSION = 1

# Everything the prompt layer needs (`EvidenceFragment.from_mapping`) plus the
# document id, without which the two-per-document cap cannot be reapplied.
POLA_FRAGMENTU = ("id_fragmentu", "id_dokumentu", "tekst", "zrodlo", "tytul",
                  "published_at", "date_kind", "url")
POLA_PROMPTU = tuple(f for f in POLA_FRAGMENTU if f != "id_dokumentu")


def query_key(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fragment_row(fragment: Any) -> dict[str, Any]:
    return {field: getattr(fragment, field) for field in POLA_FRAGMENTU}


def read_claims(path: str | Path) -> Iterator[tuple[str, str]]:
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                yield row["id_twierdzenia"], row["tekst_twierdzenia"]
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid claim input at line {number}") from exc


def wybierz(kandydaci: list[dict[str, Any]], wariant: str, do_promptu: int,
            max_z_dokumentu: int) -> list[dict[str, Any]]:
    """Reapply the recorded selection rule to a stored pool, without the index.

    Deliberately a plain function over plain dictionaries: the reader must not
    need the encoder, the reranker or Qdrant to reconstruct what a run saw.
    Ordering, the cap and the tie-breaking follow `src.retrieval.wyszukiwanie
    .select`, and `EvidenceFile` checks the result against the stored selection.
    """
    if wariant not in WARIANTY:
        raise ValueError(f"Unknown variant: {wariant}")
    klucz = "ocena_kosinusowa" if wariant == "gesty" else "ocena_rerankera"
    wybrane: list[dict[str, Any]] = []
    uzyte: dict[str, int] = {}
    for candidate in sorted(kandydaci, key=lambda c: -c[klucz]):
        document = candidate["fragment"]["id_dokumentu"]
        if uzyte.get(document, 0) >= max_z_dokumentu:
            continue
        wybrane.append(candidate)
        uzyte[document] = uzyte.get(document, 0) + 1
        if len(wybrane) == do_promptu:
            break
    return wybrane


class EvidenceFile:
    """Read side. Opens a built evidence file and answers by claim text."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.header: dict[str, Any] | None = None
        self.records: dict[str, dict[str, Any]] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "evidence_run":
                self.header = row
            elif row.get("record_type") == "evidence":
                # A resumed build appends; the last write for a claim wins, and
                # both carry the same pool because the index did not move.
                self.records[row["zapytanie_sha256"]] = row
        if self.header is None:
            raise RetrievalContractError(f"Evidence file has no run header: {self.path}")
        if self.header.get("schema_version") != SCHEMA_VERSION:
            raise RetrievalContractError("Unsupported evidence schema version")
        self.do_promptu = int(self.header["do_promptu"])
        self.max_z_dokumentu = int(self.header["max_fragmentow_z_dokumentu"])

    def __len__(self) -> int:
        return len(self.records)

    def sha256(self) -> str:
        return sha256_file(self.path)

    def get(self, query: str) -> dict[str, Any]:
        try:
            return self.records[query_key(query)]
        except KeyError:
            raise RetrievalContractError(
                "No evidence recorded for this claim; the evidence file and the "
                "claim set disagree. Rebuild the evidence rather than letting a "
                "configuration query the index on its own."
            ) from None

    def selection(self, query: str, wariant: str) -> list[dict[str, Any]]:
        """The recorded pool reduced to five, checked against the stored five."""
        record = self.get(query)
        wybrane = wybierz(record["kandydaci"], wariant, self.do_promptu, self.max_z_dokumentu)
        stored = record["wybrane"][wariant]
        if [c["id_fragmentu"] for c in wybrane] != stored:
            raise RetrievalContractError(
                f"Recomputed selection differs from the one recorded for {record['id_twierdzenia']}"
                f" in variant {wariant}; the evidence file and the selection rule have diverged")
        return wybrane


class EvidenceReplay:
    """Callable matching `src.pipeline.contracts.Retrieve`, backed by a file.

    Substitutable for the live adapter at exactly one seam, so the orchestration
    is unchanged and cannot tell the difference -- except that this one cannot
    reach the index at all, which is the point.
    """

    def __init__(self, evidence: EvidenceFile, wariant: str = "gesty_reranking") -> None:
        if wariant not in WARIANTY:
            raise ValueError(f"Unknown variant: {wariant}")
        self.evidence, self.wariant = evidence, wariant

    def __call__(self, query: str, *, trace: RetrievalTrace) -> list[dict[str, Any]]:
        # Measured under the contract's three stage names because the contract
        # requires all three, but these are replay costs: near zero, and not the
        # retrieval latency of anything. The build-time timings live in the file.
        with trace.measure("kodowanie"):
            record = self.evidence.get(query)
        with trace.measure("wyszukiwanie"):
            kandydaci = record["kandydaci"]
        with trace.measure("reranking"):
            wybrane = self.evidence.selection(query, self.wariant)

        trace.candidates = [{"id_fragmentu": c["id_fragmentu"],
                             "ocena_kosinusowa": float(c["ocena_kosinusowa"])}
                            for c in kandydaci]
        # The contract names this score `ocena_rerankera`; in the dense-only
        # variant no reranker decided anything, so the dense score stands in its
        # place, exactly as the live adapter does. The field records the score
        # the selection was actually made on.
        klucz = "ocena_kosinusowa" if self.wariant == "gesty" else "ocena_rerankera"
        trace.selected = [{"id_fragmentu": c["id_fragmentu"], "ocena_rerankera": float(c[klucz])}
                          for c in wybrane]
        return [{field: c["fragment"][field] for field in POLA_PROMPTU} for c in wybrane]


class EvidenceBuilder:
    """Write side. The only part that touches the encoder, reranker and index."""

    def __init__(self, retrieval_config: dict[str, Any]) -> None:
        # Imported here so that reading an evidence file needs neither torch nor
        # a Qdrant client: the four configurations depend on the reader only.
        from src.retrieval.wyszukiwanie import Candidate, Pipeline as Retrieval

        self.config = retrieval_config
        self.pipeline = Retrieval(retrieval_config)
        self._candidate = Candidate
        self.do_promptu = int(retrieval_config["do_promptu"])
        self.max_z_dokumentu = int(retrieval_config["max_fragmentow_z_dokumentu"])

    def build_one(self, claim_id: str, claim: str) -> dict[str, Any]:
        from src.retrieval.wyszukiwanie import select

        query = normalize_query(claim)
        czasy: dict[str, float] = {}
        started = time.perf_counter()
        vector = self.pipeline.encoder.encode([query], where="zapytanie")[0].tolist()
        czasy["kodowanie"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        pool = self.pipeline.search(vector)
        czasy["wyszukiwanie"] = (time.perf_counter() - started) * 1000

        # All twenty are reranked, not just a shortlist: the dense variant needs
        # the dense order and the reranked variant needs the cross-encoder order,
        # and both have to be derivable from this one file afterwards.
        started = time.perf_counter()
        scores = self.pipeline.reranker.score(query, [c.fragment.tekst for c in pool])
        for candidate, score in zip(pool, scores):
            candidate.wynik_rerankingu = score
        czasy["reranking"] = (time.perf_counter() - started) * 1000

        kandydaci = [{"id_fragmentu": c.fragment.id_fragmentu,
                      "ocena_kosinusowa": float(c.wynik_gesty),
                      "ocena_rerankera": float(c.wynik_rerankingu),
                      "fragment": fragment_row(c.fragment)}
                     for c in pool]

        wybrane = {}
        for wariant in WARIANTY:
            # `select` from the retrieval module, so the file is written by the
            # same rule the live pipeline applies; the reader's reimplementation
            # is checked against what this produced.
            ordered = [self._candidate(fragment=c.fragment, wynik_gesty=c.wynik_gesty,
                                       wynik_rerankingu=None if wariant == "gesty" else c.wynik_rerankingu)
                       for c in pool]
            wybrane[wariant] = [c.fragment.id_fragmentu for c in
                                select(ordered, self.do_promptu, self.max_z_dokumentu)]

        return {"record_type": "evidence", "schema_version": SCHEMA_VERSION,
                "id_twierdzenia": claim_id, "twierdzenie": query,
                "zapytanie_sha256": query_key(query),
                "kandydaci": kandydaci, "wybrane": wybrane, "czasy_ms": czasy}


def build(config: dict[str, Any], retrieval_config: dict[str, Any],
          claims: Iterable[tuple[str, str]]) -> Path:
    """Build or resume an evidence file. Existing claims are not re-queried."""
    path = Path(config["plik"])
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if path.exists():
        done = {row["id_twierdzenia"] for row in EvidenceFile(path).records.values()}

    builder = EvidenceBuilder(retrieval_config)
    if not path.exists():
        header = {
            "record_type": "evidence_run", "schema_version": SCHEMA_VERSION,
            "id_dowodow": config["id_dowodow"],
            "utworzono": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "claims_file": str(config["claims_file"]),
            "claims_sha256": sha256_file(config["claims_file"]),
            "pula_kandydatow": int(retrieval_config["pula_kandydatow"]),
            "do_promptu": int(retrieval_config["do_promptu"]),
            "max_fragmentow_z_dokumentu": int(retrieval_config["max_fragmentow_z_dokumentu"]),
            "kolekcja": retrieval_config["kolekcja"],
            "serwer": retrieval_config.get("serwer"),
            "na_serwerze": bool(builder.pipeline.na_serwerze),
            "hnsw_ef": retrieval_config.get("hnsw_ef"),
            "reranking": retrieval_config["reranking"],
            "urzadzenie": retrieval_config["urzadzenie"],
        }
        if not header["na_serwerze"]:
            # Local mode answers by exhaustive scan and never builds the HNSW
            # index section 3.4 describes. Refused rather than annotated: this
            # file is what the test run is measured on.
            raise ValueError("Evidence must be built against a Qdrant server with "
                             "the HNSW index, not the local client")
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(header, ensure_ascii=False) + "\n")

    with path.open("a", encoding="utf-8") as handle:
        for claim_id, text in claims:
            if claim_id in done:
                continue
            record = builder.build_one(claim_id, text)
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(f"  {claim_id}  {len(record['kandydaci'])} kandydatow", flush=True)
    return path


def load_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    expected = {"id_dowodow", "claims_file", "plik", "wyszukiwanie"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"Evidence config requires exactly {sorted(expected)}")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dowody.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    retrieval_config = yaml.safe_load(
        Path(config["wyszukiwanie"]).read_text(encoding="utf-8"))

    print(f"  dowody {config['id_dowodow']}  ->  {config['plik']}")
    path = build(config, retrieval_config, read_claims(config["claims_file"]))
    evidence = EvidenceFile(path)
    print(f"\n  twierdzen: {len(evidence)}")
    print(f"  SHA-256:   {evidence.sha256()}")
    print("  Ten skrot wchodzi do zamrozenia konfiguracji (config/zamrozenie.yaml).")


if __name__ == "__main__":
    main()
