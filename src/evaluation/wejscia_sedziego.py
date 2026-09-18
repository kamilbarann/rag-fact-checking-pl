"""Join recorded evidence, references and generation by permanent identifiers.

These readers never search the corpus or call a model. A mismatch is an input
error, not an invitation to substitute another claim, fragment or run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from src.evaluation.probki import claim_id
from src.generation.prompts import EvidenceFragment, PromptTemplate, build_prompt
from src.pipeline.contracts import normalize_query
from src.pipeline.dowody import EvidenceFile, POLA_PROMPTU, query_key


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Input JSONL records must be objects")
    return rows


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing nonempty {field}")
    return value


def load_planned_claims(path: str | Path) -> dict[str, str]:
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif path.suffix == ".jsonl":
        rows = _jsonl(path)
    else:
        raise ValueError("Planned claims must be a CSV or JSONL file")
    result = {}
    for row in rows:
        identifier = _text(row.get("id_twierdzenia"), "id_twierdzenia")
        if identifier in result:
            raise ValueError(f"Duplicate planned claim identifier: {identifier}")
        result[identifier] = _text(row.get("tekst_twierdzenia"), "tekst_twierdzenia")
    if not result:
        raise ValueError("The planned claim set is empty")
    return result


def load_demagog_records(path: str | Path, planned_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    planned = set(planned_ids)
    records = {}
    for row in _jsonl(path):
        identifier = claim_id(row)
        if identifier not in planned:
            continue
        if identifier in records:
            raise ValueError(f"Ambiguous Demagog claim identifier: {identifier}")
        records[identifier] = row
    if planned - records.keys():
        raise ValueError(f"Missing Demagog records: {sorted(planned - records.keys())}")
    return records


def load_reference_records(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    planned = load_planned_claims(config["twierdzenia"])
    records = load_demagog_records(config["rekordy"], planned)
    reference = {}
    for identifier, text in planned.items():
        source = records[identifier]
        if normalize_query(_text(source.get("claim"), "claim")) != normalize_query(text):
            raise ValueError(f"Planned and source claim text differ for {identifier}")
        reference[identifier] = {
            "id_twierdzenia": identifier, "tekst_twierdzenia": text,
            "werdykt_demagoga": _text(source.get("verdict"), "verdict"),
            # H1 can read references before H2 material is complete; H2 validates
            # the justification when constructing its actual input units.
            "uzasadnienie_demagoga": source.get("justification"),
            "verdict_mapped": source.get("verdict_mapped"),
            "grupa": _text(source.get("url"), "url"),
        }
    return reference


def hit_rows(evidence_path: str | Path,
             reference_records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Read both selections and their pool once, keyed by claim and fragment ID."""
    raw = _jsonl(evidence_path)
    headers = [row for row in raw if row.get("record_type") == "evidence_run"]
    if len(headers) != 1 or not raw or raw[0] != headers[0]:
        raise ValueError("Evidence requires exactly one leading run header")
    if any(row.get("record_type") not in {"evidence_run", "evidence"} for row in raw):
        raise ValueError("Unknown evidence record type")
    evidence = EvidenceFile(evidence_path)
    header = headers[0]
    if (header.get("pula_kandydatow"), header.get("do_promptu"),
            header.get("max_fragmentow_z_dokumentu")) != (20, 5, 2):
        raise ValueError("Evidence protocol must be a pool of 20, selection of 5 and document cap of 2")
    by_id, by_query = {}, {}
    for row in raw[1:]:
        identifier = _text(row.get("id_twierdzenia"), "id_twierdzenia")
        query = _text(row.get("twierdzenie"), "twierdzenie")
        if normalize_query(query) != query or row.get("zapytanie_sha256") != query_key(query):
            raise ValueError(f"Evidence query identity mismatch: {identifier}")
        if identifier in by_id or query in by_query:
            raise ValueError(f"Ambiguous evidence claim/query: {identifier}")
        by_id[identifier], by_query[query] = row, identifier
    missing = reference_records.keys() - by_id.keys()
    if missing:
        raise ValueError(f"Missing evidence claims: {sorted(missing)}")
    unexpected = by_id.keys() - reference_records.keys()
    if unexpected:
        raise ValueError(f"Unexpected evidence claims outside the planned part: {sorted(unexpected)}")
    rows = []
    canonical_fragments = {}
    for identifier, reference in reference_records.items():
        row = by_id[identifier]
        query = normalize_query(reference["tekst_twierdzenia"])
        if row["twierdzenie"] != query:
            raise ValueError(f"Reference and evidence text differ for {identifier}")
        pool = row["kandydaci"]
        if not isinstance(pool, list) or len(pool) != 20:
            raise ValueError(f"Incomplete candidate pool for {identifier}")
        fragments = {}
        for candidate in pool:
            fragment = candidate["fragment"]
            fid = candidate["id_fragmentu"]
            if fid != fragment.get("id_fragmentu") or fid in fragments:
                raise ValueError(f"Ambiguous candidate fragment for {identifier}")
            EvidenceFragment.from_mapping(fragment).validate()
            _text(fragment.get("id_dokumentu"), "id_dokumentu")
            for score in ("ocena_kosinusowa", "ocena_rerankera"):
                if type(candidate.get(score)) not in (int, float) or not math.isfinite(candidate[score]):
                    raise ValueError(f"Invalid candidate score for {identifier}")
            if fid in canonical_fragments and canonical_fragments[fid] != fragment:
                raise ValueError(f"Permanent fragment ID has conflicting content: {fid}")
            canonical_fragments[fid] = fragment
            fragments[fid] = fragment
        selections = {}
        for variant, output in (("gesty", "przed_rerankingiem"),
                                ("gesty_reranking", "po_rerankingu")):
            selected = evidence.selection(query, variant)
            if len(selected) != 5:
                raise ValueError(f"Incomplete evidence selection for {identifier}")
            selections[output] = [candidate["id_fragmentu"] for candidate in selected]
        rows.append({**reference, "pula": list(fragments.values()),
                     "wybrane": selections, "kandydaci": pool})
    return rows


def faithfulness_rows(journal_path: str | Path, run_id: str, evidence_path: str | Path,
                      reference_records: dict[str, dict[str, Any]], configuration: str,
                      *, require_complete: bool = True) -> list[dict[str, Any]]:
    from src.evaluation.dzienniki import read_journal

    journal = read_journal(journal_path, run_id)
    coverage = journal.coverage(reference_records)
    if coverage["unexpected_ids"] or (require_complete and not coverage["complete"]):
        raise ValueError(f"Incomplete or mismatched generation run: {coverage}")
    evidence_rows = {row["id_twierdzenia"]: row for row in hit_rows(evidence_path, reference_records)}
    config = journal.header["config"]
    retrieval = config.get("retrieval")
    if journal.schema == "pipeline_v1":
        if config.get("configuration_name") != configuration:
            raise ValueError("Generation configuration name differs from the requested judge task")
        if not retrieval["enabled"] or not retrieval["dowody"]:
            raise ValueError("Faithfulness requires a recorded shared evidence file")
        if Path(retrieval["dowody"]).resolve() != Path(evidence_path).resolve():
            raise ValueError("Judge and generator refer to different evidence files")
        expected_sha = retrieval.get("dowody_sha256")
        if expected_sha and expected_sha != EvidenceFile(evidence_path).sha256():
            raise ValueError("Evidence checksum differs from the generator configuration")
    elif retrieval is not True:
        raise ValueError("Faithfulness requires a retrieval-enabled generation run")
    recorded_template = journal.header["prompts"]["rag"]
    template = PromptTemplate(**recorded_template)
    if hashlib.sha256(template.text.encode("utf-8")).hexdigest() != template.sha256:
        raise ValueError("Recorded generator template checksum mismatch")
    result = []
    for identifier, reference in reference_records.items():
        row = journal.records.get(identifier)
        if row is None or row.get("status") != "ok":
            continue
        query = row["twierdzenie"]
        if normalize_query(query) != normalize_query(reference["tekst_twierdzenia"]):
            raise ValueError(f"Generator and reference claim text differ for {identifier}")
        mapping = row["odwzorowanie_numerow"]
        if not isinstance(mapping, dict) or set(mapping) != {str(i) for i in range(1, 6)}:
            raise ValueError(f"Incomplete local-to-permanent citation map for {identifier}")
        selected_ids = [mapping[str(i)] for i in range(1, 6)]
        if len(set(selected_ids)) != 5:
            raise ValueError(f"Duplicate fragment ID in generator prompt for {identifier}")
        evidence = evidence_rows[identifier]
        pool = {fragment["id_fragmentu"]: fragment for fragment in evidence["pula"]}
        if any(fid not in pool for fid in selected_ids):
            raise ValueError(f"Generator fragment absent from shared evidence for {identifier}")
        if journal.schema == "pipeline_v1":
            variant = ("przed_rerankingiem" if retrieval["wariant"] == "gesty"
                       else "po_rerankingu")
            if evidence["wybrane"][variant] != selected_ids:
                raise ValueError(f"Generator selection differs from shared evidence for {identifier}")
            expected_pool = [{key: candidate[key] for key in ("id_fragmentu", "ocena_kosinusowa")}
                             for candidate in evidence["kandydaci"]]
            if row.get("kandydaci") != expected_pool:
                raise ValueError(f"Generator candidate diagnostics differ from evidence for {identifier}")
            if [f["id_fragmentu"] for f in row["wybrane"]["po_rerankingu"]] != selected_ids:
                raise ValueError(f"Generator selection diagnostics differ for {identifier}")
            checkpoint = row.get("generation_checkpoint")
            for key in ("twierdzenie", "prompt", "odwzorowanie_numerow", "werdykt", "uzasadnienie", "cytowania"):
                if not checkpoint or checkpoint.get(key) != row.get(key):
                    raise ValueError(f"Generation checkpoint disagrees with {key} for {identifier}")
        fragments = [{key: pool[fid][key] for key in POLA_PROMPTU} for fid in selected_ids]
        built = build_prompt(query, fragments, retrieval=True, template=template)
        if built.text != row["prompt"] or row["prompt_sha256"] != template.sha256:
            raise ValueError(f"Recorded prompt does not match shared evidence for {identifier}")
        citations = row.get("cytowania")
        if (not isinstance(citations, list)
                or any(type(n) is not int or str(n) not in mapping for n in citations)
                or len(citations) != len(set(citations))):
            raise ValueError(f"Invalid recorded citations for {identifier}")
        _text(row.get("uzasadnienie"), "uzasadnienie")
        result.append({"id_twierdzenia": identifier, "id_przebiegu_generatora": run_id,
                       "tekst_twierdzenia": query, "werdykt": row["werdykt"],
                       "uzasadnienie": row["uzasadnienie"], "cytowania": citations,
                       "cytowane_id_fragmentow": [mapping[str(n)] for n in citations],
                       "odwzorowanie_numerow": mapping, "fragmenty": fragments,
                       "status": row["status"], "grupa": reference["grupa"]})
    return result
