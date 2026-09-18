"""Evaluation reads journals made by the real producers, without model calls."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.evaluation.dzienniki import read_journal
from src.generation.adapters import ModelReply, TransportError
from src.generation.config import load_config as generation_config
from src.generation.verdict import VerdictGenerator
from src.pipeline.config import load_config as pipeline_config
from src.pipeline.run import Pipeline


def answer(verdict="potwierdzone"):
    return json.dumps({"werdykt": verdict, "uzasadnienie": "Syntetyczne uzasadnienie.",
                       "cytowania": []}, ensure_ascii=False)


def adapter(*results):
    model = Mock()
    model.request_body.side_effect = lambda messages: {"messages": copy.deepcopy(messages)}
    model.send.side_effect = [ModelReply(value, {"raw": value}) if isinstance(value, str)
                             else value for value in results]
    return model


@pytest.fixture(params=["generation_v1", "pipeline_v1"])
def producer(request, tmp_path):
    def build(*results):
        config = generation_config("config/generation.yaml")
        config.update(run_id="synthetic-readers", journal=str(tmp_path / "run.jsonl"), retrieval=False)
        config["transport"]["max_attempts"] = 1
        model = adapter(*results)
        if request.param == "generation_v1":
            instance = VerdictGenerator(config, adapter=model)
            process = instance.generate
        else:
            generation_path = tmp_path / "generation.yaml"
            generation_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            pipeline = pipeline_config("config/pipeline.yaml")
            pipeline.update(run_id=config["run_id"], journal=config["journal"],
                            generation_config=str(generation_path),
                            claims_file=str(tmp_path / "claims.jsonl"), configuration_name="B-LLM")
            pipeline["retrieval"].update(enabled=False, dowody=None, dowody_sha256=None, wariant=None)
            instance = Pipeline(pipeline, adapter=model)
            process = instance.process
        return process, Path(config["journal"]), config["run_id"], request.param, model
    return build


def rewrite(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_real_producers_preserve_abstention_structural_and_transport_distinctions(producer):
    process, path, run_id, schema, model = producer(
        answer(), answer("nierozstrzygnięte"), "bad response", "bad repair",
        TransportError("synthetic timeout", retryable=True), answer("obalone"))
    originals = {}
    for claim_id in ("correct", "abstention", "structural", "transport"):
        originals[claim_id] = process(claim_id, f"Syntetyczne twierdzenie {claim_id}.")
    view = read_journal(path, run_id)
    assert view.schema == schema
    assert view.records == originals
    assert view.header["record_type"] == "run"
    assert view.diagnostics["status_ids"] == {
        "ok": ["abstention", "correct"], "structural_error": ["structural"],
        "transport_error": ["transport"], "incomplete": []}
    assert view.records["abstention"]["werdykt"] == "nierozstrzygnięte"
    coverage = view.coverage([*originals, "missing"])
    assert coverage["closed_count"] == 3
    assert coverage["missing_ids"] == ["missing"]
    assert coverage["unclosed_ids"] == ["transport"]
    assert not coverage["complete"]
    assert view.diagnostics["generation_attempts"] == 5

    resumed = process("transport", "Syntetyczne twierdzenie transport.")
    view = read_journal(path, run_id, schema=schema)
    assert view.records["transport"] == resumed
    assert len(view.records) == 4  # Headers and old failures never enter the denominator.
    assert view.diagnostics["history_rows"] == 1
    assert view.diagnostics["generation_attempts"] == 6
    assert view.coverage(originals)["complete"]
    assert not view.coverage([*originals, "missing"])["complete"]
    assert model.send.call_count == 6


def test_unexpected_and_duplicate_planned_ids_cannot_be_hidden(producer):
    process, path, run_id, _, _ = producer(answer(), answer())
    process("first", "Pierwsze syntetyczne.")
    process("extra", "Drugie syntetyczne.")
    view = read_journal(path, run_id)
    result = view.coverage(["first"])
    assert result["unexpected_ids"] == ["extra"]
    assert result["closed_count"] == 1 and not result["complete"]
    with pytest.raises(ValueError, match="unique"):
        view.coverage(["first", "first"])


def test_damaged_tail_is_reported_without_repair_and_resume_recovers(producer):
    process, path, run_id, _, _ = producer(TransportError("offline", retryable=True), answer())
    process("claim", "Syntetyczne.")
    valid_size = path.stat().st_size
    with path.open("ab") as handle:
        handle.write(b'{"record_type":"claim","unfinished":')
    original = path.read_bytes()
    view = read_journal(path, run_id)
    assert view.diagnostics["damaged_tail"]["byte_offset"] == valid_size
    assert view.diagnostics["damaged_tail"]["line"] == 3
    assert not view.coverage(["claim"])["complete"]
    assert path.read_bytes() == original
    process("claim", "Syntetyczne.")
    resumed = read_journal(path, run_id)
    assert resumed.diagnostics["damaged_tail"] is None
    assert resumed.coverage(["claim"])["complete"]
    assert resumed.diagnostics["history_rows"] == 1


def test_tail_damage_blocks_complete_even_if_all_known_claims_are_closed(producer):
    process, path, run_id, _, _ = producer(answer())
    process("claim", "Syntetyczne.")
    with path.open("ab") as handle:
        handle.write(b'{"new_claim":')
    assert not read_journal(path, run_id).coverage(["claim"])["complete"]


def test_middle_corruption_is_an_error_not_a_partial_sample(producer):
    process, path, run_id, _, _ = producer(answer())
    process("claim", "Syntetyczne.")
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b"corrupt\n" + lines[1])
    with pytest.raises(ValueError, match="Corrupt journal at line 2"):
        read_journal(path, run_id)


def test_headerless_and_mixed_runs_are_rejected(producer):
    process, path, run_id, _, _ = producer(answer())
    process("claim", "Syntetyczne.")
    rows = load_lines(path)
    rewrite(path, rows[1:])
    with pytest.raises(ValueError, match="no run header"):
        read_journal(path, run_id)
    rewrite(path, rows)
    with pytest.raises(ValueError, match="requested run"):
        read_journal(path, "other-run")
    rows[1]["id_przebiegu"] = "other-run"
    rewrite(path, rows)
    with pytest.raises(ValueError, match="Mixed run"):
        read_journal(path, run_id)


def test_second_header_is_not_silently_skipped(producer):
    process, path, run_id, _, _ = producer(answer())
    process("claim", "Syntetyczne.")
    rows = load_lines(path)
    rewrite(path, [*rows, rows[0]])
    with pytest.raises(ValueError, match="Only one initial run header"):
        read_journal(path, run_id)


def test_ascii_abstention_is_not_silently_normalized(producer):
    process, path, run_id, schema, _ = producer(answer("nierozstrzygnięte"))
    process("claim", "Syntetyczne.")
    rows = load_lines(path)
    rows[1]["werdykt"] = "nierozstrzygniete"
    if schema == "pipeline_v1":
        rows[1]["generation_checkpoint"]["werdykt"] = "nierozstrzygniete"
    rewrite(path, rows)
    with pytest.raises(ValueError, match="not normalized"):
        read_journal(path, run_id)


def test_schema_is_detected_from_header_and_requested_schema_is_checked(producer):
    process, path, run_id, schema, _ = producer(answer())
    process("claim", "Syntetyczne.")
    opposite = "pipeline_v1" if schema == "generation_v1" else "generation_v1"
    with pytest.raises(ValueError, match="differs from detected"):
        read_journal(path, run_id, schema=opposite)


def test_missing_file_and_empty_file_are_not_empty_completed_runs(tmp_path):
    path = tmp_path / "missing.jsonl"
    with pytest.raises(FileNotFoundError):
        read_journal(path, "synthetic")
    path.write_text("")
    with pytest.raises(ValueError, match="no run header"):
        read_journal(path, "synthetic")


@pytest.mark.parametrize("field", ["input_sha256", "attempts"])
def test_generation_resume_rejects_changed_inputs_or_attempt_prefix(producer, field):
    process, path, run_id, schema, _ = producer(TransportError("offline", retryable=True), answer())
    process("claim", "Syntetyczne.")
    process("claim", "Syntetyczne.")
    rows = load_lines(path)
    current = rows[-1] if schema == "generation_v1" else rows[-1]["generation_checkpoint"]
    if field == "input_sha256":
        current[field] = "changed-hash"
    else:
        current["attempts"][0]["request"] = {"changed": "request"}
    rewrite(path, rows)
    with pytest.raises(ValueError, match="changed input_sha256|rewrote the attempt prefix"):
        read_journal(path, run_id)


def test_duplicate_closed_records_are_only_allowed_when_identical_generation(producer):
    process, path, run_id, schema, _ = producer(answer())
    process("claim", "Syntetyczne.")
    rows = load_lines(path)
    rewrite(path, [*rows, rows[1]])
    if schema == "pipeline_v1":
        with pytest.raises(ValueError, match="Duplicate run/claim"):
            read_journal(path, run_id)
        return
    view = read_journal(path, run_id)
    assert view.diagnostics["duplicate_closed_rows"] == 1
    assert view.diagnostics["history_rows"] == 0
    assert view.coverage(["claim"])["closed_count"] == 1
    changed = copy.deepcopy(rows[1])
    changed["uzasadnienie"] = "Different answer."
    rewrite(path, [*rows, changed])
    with pytest.raises(ValueError, match="Conflicting repeated closed"):
        read_journal(path, run_id)


@pytest.mark.parametrize("flag", ["zamkniety", "uwzglednic_w_metrykach", "do_ponowienia"])
def test_pipeline_closure_flags_must_match_status(producer, flag):
    process, path, run_id, schema, _ = producer(answer())
    if schema != "pipeline_v1":
        pytest.skip("Pipeline-only fields")
    process("claim", "Syntetyczne.")
    rows = load_lines(path)
    rows[1][flag] = not rows[1][flag]
    rewrite(path, rows)
    with pytest.raises(ValueError, match=f"{flag} contradicts"):
        read_journal(path, run_id)


def test_pipeline_real_interruption_during_repair_is_incomplete_then_resumable(producer):
    process, path, run_id, schema, _ = producer("bad first answer", KeyboardInterrupt(), answer())
    if schema != "pipeline_v1":
        pytest.skip("Pipeline owns durable per-attempt checkpoints")
    with pytest.raises(KeyboardInterrupt):
        process("claim", "Syntetyczne.")
    view = read_journal(path, run_id)
    assert view.diagnostics["status_ids"]["incomplete"] == ["claim"]
    assert view.diagnostics["status_ids"]["structural_error"] == []
    assert view.diagnostics["generation_attempts"] == 1
    assert not view.coverage(["claim"])["complete"]
    process("claim", "Syntetyczne.")
    view = read_journal(path, run_id)
    assert view.coverage(["claim"])["complete"]
    assert view.diagnostics["history_rows"] == 1
    assert view.diagnostics["generation_attempts"] == 2


def test_pipeline_can_be_read_from_disk_during_a_real_generation_checkpoint(producer):
    process, path, run_id, schema, model = producer(answer())
    if schema != "pipeline_v1":
        pytest.skip("GenerationJournal writes the whole result after produce returns")
    def inspect_request(body):
        view = read_journal(path, run_id)
        assert view.records["claim"]["status"] == "in_progress"
        assert view.diagnostics["status_ids"]["incomplete"] == ["claim"]
        assert not view.coverage(["claim"])["complete"]
        return ModelReply(answer(), {"raw": answer()})
    model.send.side_effect = inspect_request
    process("claim", "Syntetyczne.")
    assert read_journal(path, run_id).coverage(["claim"])["complete"]
