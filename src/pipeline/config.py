"""Orchestration settings are separate from provider generation settings."""

import copy
import re
from pathlib import Path
from typing import Any

import yaml

# The two selections derivable from one recorded pool of twenty: ordering by the
# dense score, or by the cross-encoder score. Named here so a run configuration
# cannot ask for a third.
WARIANTY = ("gesty", "gesty_reranking")


def validate_config(value: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(value)
    if not isinstance(config, dict) or set(config) != {
        "run_id", "configuration_name", "generation_config", "claims_file", "journal", "corpus", "retrieval",
    }:
        raise ValueError("Unknown or missing pipeline parameters")
    for key in ("run_id", "configuration_name", "generation_config", "claims_file", "journal"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be nonempty text")
    corpus = config["corpus"]
    if not isinstance(corpus, dict) or set(corpus) != {"version", "manifest_sha256"}:
        raise ValueError("Corpus version and manifest_sha256 are required")
    if not isinstance(corpus["version"], str) or not corpus["version"].strip():
        raise ValueError("Corpus version must be nonempty")
    checksum = corpus["manifest_sha256"]
    if checksum is not None and (not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
        raise ValueError("Corpus checksum must be SHA-256 or null for an unfrozen development run")
    retrieval = config["retrieval"]
    if not isinstance(retrieval, dict) or set(retrieval) != {
        "enabled", "backend_id", "top_k_candidates", "top_k_prompt", "max_chunks_per_document",
        "dowody", "dowody_sha256", "wariant",
    }:
        raise ValueError("Unknown or missing retrieval interface parameters")
    if type(retrieval["enabled"]) is not bool:
        raise ValueError("retrieval.enabled must be boolean")
    if not isinstance(retrieval["backend_id"], str) or not retrieval["backend_id"].strip():
        raise ValueError("retrieval.backend_id must be nonempty")
    for key, expected in (("top_k_candidates", 20), ("top_k_prompt", 5), ("max_chunks_per_document", 2)):
        if type(retrieval[key]) is not int or retrieval[key] != expected:
            raise ValueError(f"The protocol requires {key}={expected}")
    validate_evidence(retrieval)
    return config


def validate_evidence(retrieval: dict[str, Any]) -> None:
    """Every RAG configuration names a prebuilt evidence file, and only that.

    The four configurations of table 2.3 are compared in order to attribute
    differences to the generator, which holds only if they were shown the same
    fragments. Approximate search does not guarantee that on its own, so the
    evidence is built once (`src/pipeline/dowody.py`) and replayed here. Naming
    the file in the run configuration is what makes a run unable to reach the
    index at all.

    The checksum is null only while the configuration is unfrozen, exactly like
    `corpus.manifest_sha256`; a frozen run pins the evidence the way it pins the
    corpus. The no-retrieval configurations carry nulls throughout because they
    are given no fragments at all, and a path there would suggest evidence that
    never reached a prompt.

    `dowody: null` with retrieval enabled is the live-index path, which remains
    available for diagnostics and for building the evidence in the first place.
    It is not a comparison configuration: `src/pipeline/przebieg.py` refuses it,
    so a run of table 2.3 cannot reach the index by leaving a field empty.
    """
    checksum = retrieval["dowody_sha256"]
    if checksum is not None and (not isinstance(checksum, str)
                                 or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
        raise ValueError("retrieval.dowody_sha256 must be SHA-256 or null while unfrozen")
    if not retrieval["enabled"]:
        if retrieval["dowody"] is not None or retrieval["wariant"] is not None or checksum is not None:
            raise ValueError("A no-retrieval configuration receives no evidence file")
        return
    if retrieval["wariant"] not in WARIANTY:
        raise ValueError(f"retrieval.wariant must be one of {list(WARIANTY)}")
    dowody = retrieval["dowody"]
    if dowody is not None and (not isinstance(dowody, str) or not dowody.strip()):
        raise ValueError("retrieval.dowody must be an evidence file path or null")
    if dowody is None and checksum is not None:
        raise ValueError("A checksum without an evidence file pins nothing")


def load_config(path: str | Path) -> dict[str, Any]:
    return validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
