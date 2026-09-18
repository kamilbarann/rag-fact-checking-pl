"""Read the actual generation and pipeline journals without repairing evidence.

Only the two producer schemas are supported. Readers do not acquire a producer
transaction (which would repair a partial tail) and never write to the journal.
Historical attempts are diagnostics, not additional evaluation observations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SCHEMAS = {"generation_v1", "pipeline_v1"}
CLOSED = {"ok", "structural_error"}
VERDICTS = {"potwierdzone", "obalone", "nierozstrzygnięte"}
INCOMPLETE = {"in_progress", "interrupted", "pipeline_error"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Non-JSON constant: {value}")


def _load(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    rows = []
    damaged_tail = None
    raw = path.read_bytes()  # Missing files remain an explicit FileNotFoundError.
    lines = raw.splitlines(keepends=True)
    offset = 0
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line, object_pairs_hook=_unique_object,
                             parse_constant=_invalid_constant)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if number != len(lines) or not rows:
                raise ValueError(f"Corrupt journal at line {number}: {exc}") from exc
            damaged_tail = {"line": number, "byte_offset": offset, "reason": str(exc)}
            break
        _require(isinstance(row, dict), f"Journal line {number} must be an object")
        rows.append(row)
        offset += len(line)
    _require(bool(rows), "Journal has no run header; headerless historical schemas are unsupported")
    return rows, damaged_tail


def _schema(header: dict[str, Any], run_id: str, requested: str | None) -> str:
    _require(header.get("record_type") == "run",
             "Journal has no run header; headerless historical schemas are unsupported")
    _require(header.get("id_przebiegu") == run_id, "Journal run_id differs from the requested run")
    _require(isinstance(header.get("config"), dict), "Run header lacks its config")
    _require(header["config"].get("run_id") == run_id, "Run header config has a different run_id")
    _require(isinstance(header.get("source_sha256"), dict) and bool(header["source_sha256"]),
             "Run header lacks source hashes")
    _require(isinstance(header.get("prompts"), dict) and bool(header["prompts"]),
             "Run header lacks prompt metadata")
    if "schema_version" in header:
        _require(type(header["schema_version"]) is int and header["schema_version"] == 1,
                 "Unsupported pipeline journal schema_version")
        _require(isinstance(header.get("generation_config"), dict)
                 and header["generation_config"].get("run_id") == run_id,
                 "Pipeline header lacks its generation config or has a different run_id")
        _require(header.get("nazwa_konfiguracji") == header["config"].get("configuration_name")
                 and _text(header.get("nazwa_konfiguracji")),
                 "Pipeline header has inconsistent configuration names")
        detected = "pipeline_v1"
    else:
        _require("generation_config" not in header, "Ambiguous journal schema")
        detected = "generation_v1"
    _require(requested is None or requested == detected,
             f"Requested schema {requested!r} differs from detected {detected}")
    return detected


def _key(row: dict[str, Any], run_id: str) -> None:
    _require(row.get("record_type") == "claim", "Only one initial run header followed by claims is allowed")
    _require(row.get("id_przebiegu") == run_id, "Mixed run IDs in one journal")
    _require(_text(row.get("id_twierdzenia")), "Claim lacks a permanent ID")
    _require(_text(row.get("input_sha256")), "Claim lacks input_sha256")


def _output(row: dict[str, Any]) -> None:
    if row["status"] == "ok":
        _require(row.get("werdykt") in VERDICTS, "Unknown saved verdict; values are not normalized")
        _require(_text(row.get("uzasadnienie")), "Successful verdict lacks an explanation")
        _require(isinstance(row.get("cytowania"), list)
                 and all(type(value) is int for value in row["cytowania"]),
                 "Successful verdict lacks its original citations")
    else:
        _require(row.get("werdykt") is None and row.get("cytowania") is None
                 and row.get("uzasadnienie") is None,
                 "Non-successful record contains a parsed verdict")


def _generation(row: dict[str, Any], run_id: str) -> None:
    _key(row, run_id)
    _require(row.get("status") in CLOSED | {"transport_error", "in_progress"},
             "Unsupported generation record status")
    _output(row)
    attempts = row.get("attempts")
    _require(isinstance(attempts, list), "Generation record lacks attempts")
    for index, attempt in enumerate(attempts, 1):
        _require(isinstance(attempt, dict) and type(attempt.get("number")) is int
                 and attempt["number"] == index, "Generation attempt numbers must be contiguous")
        _require(attempt.get("status") in CLOSED | {"transport_error"},
                 "Unknown generation attempt status")
        _require(type(attempt.get("repair_round")) is int and attempt["repair_round"] in {0, 1},
                 "Unknown generation repair round")
        _require(isinstance(attempt.get("request"), dict), "Generation attempt lacks its original request")
        if attempt["status"] in CLOSED:
            _require(isinstance(attempt.get("response_text"), str) and "raw_response" in attempt,
                     "Answered generation attempt lacks its raw response")
        else:
            _require(_text(attempt.get("error")), "Transport attempt lacks a reason")
    if row["status"] != "in_progress":
        _require(bool(attempts) and attempts[-1]["status"] == row["status"],
                 "Generation status contradicts its final attempt")
    if row["status"] == "structural_error":
        _require(_text(attempts[-1].get("error")), "Structural failure lacks a reason")


def _prefix(previous: dict[str, Any], current: dict[str, Any], *, growing: bool = False) -> None:
    for key in ("id_przebiegu", "id_twierdzenia", "input_sha256", "prompt", "prompt_version",
                "prompt_sha256", "odwzorowanie_numerow", "started_at", "twierdzenie"):
        _require(previous.get(key) == current.get(key), f"Resumed generation changed {key}")
    before, after = previous["attempts"], current["attempts"]
    _require(len(after) >= len(before) and after[:len(before)] == before,
             "Resumed generation rewrote the attempt prefix")
    if growing:
        _require(len(after) > len(before), "Resumed generation did not add an attempt")


def _pipeline_state(row: dict[str, Any], header: dict[str, Any]) -> None:
    _key(row, header["id_przebiegu"])
    _require(type(row.get("schema_version")) is int and row["schema_version"] == 1,
             "Unsupported pipeline claim schema_version")
    status = row.get("status")
    _require(status in CLOSED | INCOMPLETE | {"transport_error"}, "Unknown pipeline status")
    _require(row.get("nazwa_konfiguracji") == header["nazwa_konfiguracji"],
             "Pipeline claim belongs to a different configuration")
    generation = header["generation_config"]
    model = generation["models"][generation["model_profile"]]
    _require(row.get("model") == model["model"] and row.get("dostawca") == model["provider"],
             "Pipeline claim model differs from the run header")
    closed = status in CLOSED
    for key, expected in (("zamkniety", closed), ("uwzglednic_w_metrykach", closed),
                          ("do_ponowienia", not closed)):
        _require(row.get(key) is expected, f"Pipeline {key} contradicts status {status}")
    _output(row)
    if status not in {"ok", "in_progress"}:
        error = row.get("blad")
        _require(isinstance(error, dict) and error.get("rodzaj") == status
                 and _text(error.get("powod")), "Pipeline failure lacks a matching reason")
    checkpoint = row.get("generation_checkpoint")
    if checkpoint is not None:
        _require(isinstance(checkpoint, dict), "Invalid generation checkpoint")
        _generation(checkpoint, header["id_przebiegu"])
        _require(checkpoint["id_twierdzenia"] == row["id_twierdzenia"],
                 "Checkpoint belongs to another claim")
    if closed:
        _require(checkpoint is not None and checkpoint["status"] == status,
                 "Closed pipeline record lacks a matching generation checkpoint")
        for key in ("werdykt", "uzasadnienie", "cytowania", "odwzorowanie_numerow", "prompt"):
            _require(row.get(key) == checkpoint.get(key), f"Pipeline changed generation field {key}")


def _pipeline(row: dict[str, Any], header: dict[str, Any]) -> None:
    _pipeline_state(row, header)
    history = row.get("historia_prob")
    _require(isinstance(history, list), "Pipeline record lacks historia_prob")
    _require(type(row.get("numer_proby")) is int and row["numer_proby"] == len(history) + 1,
             "Pipeline attempt number contradicts its history")
    previous_checkpoint = None
    for number, previous in enumerate([*history, row], 1):
        _require(isinstance(previous, dict), "Pipeline history entry must be an object")
        if previous is not row:
            _pipeline_state(previous, header)
            _require("historia_prob" not in previous and previous["status"] not in CLOSED,
                     "Pipeline history contains a closed or nested attempt")
        _require(previous.get("numer_proby") == number, "Pipeline history has inconsistent attempt numbers")
        for key in ("id_twierdzenia", "input_sha256", "twierdzenie_wejsciowe"):
            _require(previous.get(key) == row.get(key), f"Pipeline history changed {key}")
        checkpoint = previous.get("generation_checkpoint")
        if previous_checkpoint is not None:
            _require(checkpoint is not None, "Pipeline discarded its generation checkpoint")
            _prefix(previous_checkpoint, checkpoint)
        if checkpoint is not None:
            previous_checkpoint = checkpoint


@dataclass(frozen=True)
class JournalView:
    header: dict[str, Any]
    records: dict[str, dict[str, Any]]
    schema: str
    diagnostics: dict[str, Any]

    def coverage(self, planned_ids: Iterable[str]) -> dict[str, Any]:
        planned = list(planned_ids)
        _require(all(_text(value) for value in planned), "Planned claim IDs must be nonempty strings")
        _require(len(planned) == len(set(planned)), "Planned claim IDs must be unique")
        expected, actual = set(planned), set(self.records)
        status_ids = {status: sorted(expected.intersection(ids))
                      for status, ids in self.diagnostics["status_ids"].items()}
        closed = set(status_ids["ok"]) | set(status_ids["structural_error"])
        missing, unexpected = sorted(expected - actual), sorted(actual - expected)
        unclosed = sorted((actual & expected) - closed)
        return {"planned_count": len(expected), "actual_count": len(actual),
                "closed_count": len(closed), "status_ids": status_ids,
                "missing_ids": missing, "unexpected_ids": unexpected, "unclosed_ids": unclosed,
                "damaged_tail": self.diagnostics["damaged_tail"],
                "complete": not (missing or unexpected or unclosed or self.diagnostics["damaged_tail"])}


def read_journal(path: str | Path, run_id: str, *, schema: str | None = None) -> JournalView:
    """Return the current observation per permanent claim ID, preserving raw data."""
    _require(_text(run_id), "A nonempty run_id is required")
    _require(schema is None or schema in SCHEMAS, "Unsupported requested journal schema")
    rows, damaged_tail = _load(Path(path))
    header = rows[0]
    detected = _schema(header, run_id, schema)
    records: dict[str, dict[str, Any]] = {}
    duplicate_closed = 0
    for row in rows[1:]:
        if detected == "pipeline_v1":
            _pipeline(row, header)
        else:
            _generation(row, run_id)
        claim_id = row["id_twierdzenia"]
        previous = records.get(claim_id)
        if previous is not None:
            _require(detected != "pipeline_v1", "Duplicate run/claim object in pipeline journal")
            if previous["status"] in CLOSED:
                _require(previous == row, "Conflicting repeated closed generation record")
                duplicate_closed += 1
            else:
                _prefix(previous, row, growing=True)
        records[claim_id] = row
    status_ids = {name: [] for name in ("ok", "structural_error", "transport_error", "incomplete")}
    for claim_id, row in records.items():
        category = "incomplete" if row["status"] in INCOMPLETE else row["status"]
        status_ids[category].append(claim_id)
    for ids in status_ids.values():
        ids.sort()
    history_rows = (sum(len(row["historia_prob"]) for row in records.values())
                    if detected == "pipeline_v1" else len(rows) - 1 - len(records) - duplicate_closed)
    attempts = sum(len((row.get("generation_checkpoint") or {}).get("attempts", []))
                   if detected == "pipeline_v1" else len(row["attempts"]) for row in records.values())
    diagnostics = {"schema": detected, "physical_claim_rows": len(rows) - 1,
                   "unique_claims": len(records), "history_rows": history_rows,
                   "generation_attempts": attempts, "status_ids": status_ids,
                   "closed_ids": sorted(status_ids["ok"] + status_ids["structural_error"]),
                   "damaged_tail": damaged_tail, "duplicate_closed_rows": duplicate_closed}
    return JournalView(header, records, detected, diagnostics)
