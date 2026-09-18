"""Prefill evidence and paired cache alarms, independent of evaluation code."""

import copy
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.experiments import h3, h3_cache, h3_server
from src.experiments.h3_cache import attach_prompt_metrics, compare_prefill
from tests.test_h3 import Clock, Engine, ROOT, claims, config, generation_evidence


def observation(milliseconds=2):
    return {"status": "ok", "generation": generation_evidence(milliseconds=milliseconds)}


@pytest.mark.parametrize("change", [
    {"prompt_tokens_evaluated": 1, "cached_prompt_tokens": 99},
    {"prompt_tokens_evaluated": 101, "cached_prompt_tokens": -1},
    {"prompt_tokens": 99}, {"context_reset": False}, {"policy": "cache_prompt_false"},
    {"server_version": "ollama==0.33.2"}, {"protocol": 0}, {"prompt_eval_ms": 0},
    {"prompt_eval_ms": float("nan")}, {"prompt_eval_ms": True},
])
def test_invalid_server_evidence_preserves_raw_response_and_stops(change):
    row = observation()
    row["generation"]["attempts"][0]["raw_response"]["h3_prompt"].update(change)
    raw = row["generation"]["attempts"][0]["raw_response"]
    attach_prompt_metrics(row)
    assert row["status"] == "cache_error"
    assert row["generation"]["attempts"][0]["raw_response"] is raw
    assert row["error"].startswith("H3 przerwane")


def test_prefill_is_not_total_generation_time_and_checks_repairs_too():
    row = observation(52)
    row["czasy_ms"] = {"generowanie": 90000}
    repair = copy.deepcopy(row["generation"]["attempts"][0])
    repair["repair_round"] = 1
    repair["raw_response"]["h3_prompt"]["prompt_eval_ms"] = 60
    row["generation"]["attempts"].append(repair)
    attach_prompt_metrics(row)
    assert row["status"] == "ok"
    assert row["prompt_metrics"]["prompt_eval_ms"] == 52
    assert [r["prompt_eval_ms"] for r in row["prompt_metrics"]["requests"]] == [52, 60]
    del repair["raw_response"]["h3_prompt"]
    attach_prompt_metrics(row)
    assert row["status"] == "cache_error"


def test_transport_attempt_without_response_does_not_supply_fake_timing():
    row = observation()
    row["generation"]["attempts"].insert(0, {"repair_round": 0, "error": "timeout"})
    attach_prompt_metrics(row)
    assert row["status"] == "ok"
    assert len(row["prompt_metrics"]["requests"]) == 1
    row = {"status": "ok", "generation": {"attempts": []}, "czasy_ms": {"generowanie": 10}}
    attach_prompt_metrics(row)
    assert row["status"] == "cache_error"


def paired_rows(claims, later=20, first=52):
    rows = []
    for claim in claims:
        slots = []
        for duration in (first, later):
            value = observation(duration)
            attach_prompt_metrics(value)
            slots.append([value])
        rows.append({"id_twierdzenia": claim["id"], "repetitions": slots, "warmups": []})
    return rows


def test_hand_calculated_sign_test_and_bonferroni(config):
    sample = [{"id": str(i), "group": f"https://example.org/{i}"} for i in range(12)]
    result = compare_prefill(paired_rows(sample), sample, config, 1)
    # 12 independent groups, all slower in round 1: under H0 each sign has
    # probability 1/2. P(X >= 12) = C(12,12)/2**12 = 1/4096 = 0.000244140625.
    # Four planned looks: 0.01/4 = 0.0025. Median drop = 1 - 20/52 = 8/13.
    assert result["p_value"] == 1 / 4096
    assert result["alpha_per_look"] == .0025
    assert result["relative_median_drop"] == pytest.approx(8 / 13)
    assert result["status"] == "failed"
    for claim in sample:
        claim["group"] = "https://example.org/shared"
    result = compare_prefill(paired_rows(sample), sample, config, 1)
    assert result["n_groups"] == 1
    assert result["p_value"] == .5  # Twelve correlated claims are NOT twelve trials.
    assert result["status"] == "passed"


@pytest.mark.parametrize("later,expected", [(52, "passed"), (60, "passed"), (50, "passed"), (20, "failed")])
def test_significance_and_operational_drop_are_both_required(config, claims, later, expected):
    result = compare_prefill(paired_rows(claims, later), claims, config, 1)
    assert result["status"] == expected


def test_different_prompt_or_missing_prefill_cannot_pass(config, claims):
    rows = paired_rows(claims)
    rows[0]["repetitions"][1][0]["prompt_metrics"]["prompt_sha256"] = "changed"
    assert compare_prefill(rows, claims, config, 1)["status"] == "failed"
    rows = paired_rows(claims)
    rows[0]["repetitions"][1][0]["prompt_metrics"]["prompt_eval_ms"] = float("nan")
    assert compare_prefill(rows, claims, config, 1)["status"] == "failed"


def test_timing_alarm_is_durable_and_cannot_be_bypassed_by_resume(config, claims):
    clock = Clock()
    engine = Engine(clock)
    generate = engine.generate

    def decreasing(*args):
        result = generate(*args)
        result["attempts"][0]["raw_response"]["h3_prompt"]["prompt_eval_ms"] = 2 if engine.calls <= 41 else .5
        return result

    engine.generate = decreasing
    rows = h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 81  # Warmup + two rounds; no third-round generation.
    assert rows[0]["cache_checks"][0]["status"] == "failed"
    assert "Podejrzenie cache" in h3_cache.cache_failure(rows)
    resumed = h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 81
    assert resumed == rows
    report = h3.summarize(rows, claims, config, h3.load_statistics(ROOT / "config/statystyka.yaml"))
    assert report["h3"] == "invalid_cache_control_no_inference"
    assert not report["stages_ms"]
    # Simulate a crash after the last measurement save but before saving the
    # alarm: reconstruction must still stop, before even doing another warmup.
    disk = [json.loads(line) for line in Path(config["journal"]).read_text().splitlines()]
    for row in disk:
        row.pop("cache_checks", None)
    Path(config["journal"]).write_text("".join(json.dumps(row) + "\n" for row in disk))
    h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 81


def test_missing_warmup_telemetry_aborts_before_any_measurement(config, claims):
    clock = Clock()
    engine = Engine(clock)
    generate = engine.generate

    def uninstrumented(*args):
        result = generate(*args)
        result.pop("attempts")
        return result

    engine.generate = uninstrumented
    rows = h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 1
    assert rows[0]["warmups"][0]["status"] == "cache_error"
    assert all(not slot for row in rows for slot in row["repetitions"])
    h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 1


@pytest.mark.parametrize("update", [{}, {"gpu_offload": False}, {"source_sha256": "other"},
                                  {"policy": "cache_prompt_false"}, {"server_version": "other"}])
def test_capabilities_require_matching_server_source_version_and_gpu(monkeypatch, update):
    data = {"protocol": h3_server.PROTOCOL, "policy": h3_server.POLICY, "server_version": h3_server.VERSION,
            "measurement_path": h3_server.MEASUREMENT_PATH, "gpu_offload": True,
            "source_sha256": hashlib.sha256(Path(h3_server.__file__).read_bytes()).hexdigest(), **update}
    calls = []

    def open_url(url, timeout):
        calls.append(url)
        return io.StringIO(json.dumps(data))

    monkeypatch.setattr(h3_cache.urllib.request, "build_opener", lambda *a: SimpleNamespace(open=open_url))
    if update:
        with pytest.raises(h3_cache.CacheControlError):
            h3_cache.check_server("http://localhost:8095/v1/chat/completions")
    else:
        assert h3_cache.check_server("http://localhost:8095/v1/chat/completions") == data
    assert calls == ["http://localhost:8095/h3/capabilities"]


def test_stock_server_missing_capabilities_is_fatal(monkeypatch):
    def missing(*args, **kwargs):
        raise OSError("404")
    monkeypatch.setattr(h3_cache.urllib.request, "build_opener", lambda *a: SimpleNamespace(open=missing))
    with pytest.raises(h3_cache.CacheControlError, match="h3_server"):
        h3_cache.check_server("http://127.0.0.1:8080/v1/chat/completions")


@pytest.mark.parametrize("settings", [None, {}, {"policy": "cache_prompt_false", "min_relative_median_drop": .2,
                                               "familywise_alpha": .01}])
def test_config_cannot_silently_disable_reset(settings):
    with pytest.raises(ValueError):
        h3_cache.validate_settings(settings)


def test_formal_engine_routes_only_its_adapter_through_the_verified_server(config, monkeypatch):
    class Component:
        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="frozen-revision"))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="synthetic", backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(synchronize=lambda: None)))
    monkeypatch.setitem(sys.modules, "qdrant_client", SimpleNamespace(QdrantClient=object))
    monkeypatch.setitem(sys.modules, "src.index.buduj", SimpleNamespace(Encoder=Component))
    monkeypatch.setitem(sys.modules, "src.retrieval.wyszukiwanie", SimpleNamespace(Reranker=Component))
    monkeypatch.setattr(h3, "connect_collection", lambda *a: SimpleNamespace(close=lambda: None))
    checked = []
    def check(endpoint):
        checked.append(endpoint)
        return {"policy": h3_server.POLICY}
    monkeypatch.setattr(h3, "check_server", check)
    config["device"] = "mps"
    original = Path(config["generation_config"]).read_bytes()
    frozen = {"models": {role: {"version": "frozen-revision"} for role in ("embedding", "reranker")},
              "collection": {"name": "korpus"}}
    engine = h3.LocalH3Engine(config, frozen)
    adapter = engine.generator.adapter
    assert checked == ["http://127.0.0.1:18080/v1/chat/completions"]
    assert adapter.model["endpoint"] == "http://127.0.0.1:18080/h3/v1/chat/completions"
    assert "cache_prompt" not in adapter.request_body([{"role": "user", "content": "claim"}])
    assert adapter.session.trust_env is False
    assert Path(config["generation_config"]).read_bytes() == original
    engine.close()
