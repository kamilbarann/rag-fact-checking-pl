"""Run one configuration of table 2.3 against a prebuilt evidence file.

    uv run python -m src.pipeline.przebieg --config config/przebieg_b_rag.yaml

This is the entry point the four comparison configurations use, and it replaces
`src/pipeline/adapter_wyszukiwania.py` for them. The difference is the whole
point: that module connects the orchestration to a live index, this one connects
it to `src/pipeline/dowody.py`, and **nothing reachable from here can query
Qdrant, encode a claim or run the reranker.** The retrieval modules are never
imported, so a configuration cannot silently fall back on its own search when
the evidence file is missing a claim -- it fails.

A RAG configuration replays the pool recorded for its claim and reduces it to
five under the variant its configuration names. A no-retrieval configuration is
given no evidence at all: the orchestration skips retrieval entirely, and the
run configuration is required to carry nulls where the evidence file would be.

Before a frozen run the evidence checksum in the configuration must match the
file on disk. While the configuration is unfrozen the checksum may be null, and
then this only reports what it would have been.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.pipeline.config import load_config
from src.pipeline.dowody import EvidenceFile, EvidenceReplay
from src.pipeline.run import Pipeline as Orchestration
from src.pipeline.run import read_claims


def connect(config: dict[str, Any]) -> tuple[Any, EvidenceFile | None]:
    """The evidence replay for a RAG configuration; nothing for the others."""
    retrieval = config["retrieval"]
    if not retrieval["enabled"]:
        return None, None
    if retrieval["dowody"] is None:
        # The live-index path exists for diagnostics and for building evidence,
        # but not here: a comparison configuration that fetched its own pool
        # would defeat the reason this entry point exists.
        raise ValueError(
            "A comparison run must name a prebuilt evidence file; retrieval.dowody "
            "is null, which is the live-index path. Build it with "
            "python -m src.pipeline.dowody, or run the live path through "
            "src/pipeline/adapter_wyszukiwania.py if this is a diagnostic.")
    evidence = EvidenceFile(retrieval["dowody"])
    recorded = retrieval["dowody_sha256"]
    actual = evidence.sha256()
    if recorded is not None and recorded != actual:
        raise ValueError(
            f"Evidence file does not match the configuration: expected {recorded}, "
            f"found {actual}. A run must use the evidence its configuration pins.")
    return EvidenceReplay(evidence, retrieval["wariant"]), evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    retrieve, evidence = connect(config)

    print(f"  przebieg {config['run_id']}, konfiguracja {config['configuration_name']}")
    if evidence is None:
        print("  bez retrievalu: model nie dostaje fragmentow")
    else:
        print(f"  dowody:   {config['retrieval']['dowody']}  "
              f"({len(evidence)} twierdzen, wariant {config['retrieval']['wariant']})")
        print(f"  SHA-256:  {evidence.sha256()}"
              + ("" if config["retrieval"]["dowody_sha256"] else "  (konfiguracja niezamrozona)"))
    print(f"  dziennik: {config['journal']}\n", flush=True)

    orchestration = (Orchestration(config, retrieve=retrieve) if retrieve
                     else Orchestration(config))
    counts: dict[str, int] = {}
    for record in orchestration.run(read_claims(config["claims_file"])):
        key = record.get("werdykt") or record.get("status") or "brak"
        counts[key] = counts.get(key, 0) + 1
        print(f"  {record['id_twierdzenia']}  {key}", flush=True)

    print("\n  podsumowanie:")
    for key, count in sorted(counts.items()):
        print(f"    {key:24} {count}")


if __name__ == "__main__":
    main()
