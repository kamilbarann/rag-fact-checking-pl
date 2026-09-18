"""No models or index: a fake clock verifies the full latency boundary."""

import json
from pathlib import Path

import pytest
import yaml

from src.evaluation.statystyka import load_config as load_statistics
from src.experiments import h3
from src.experiments.h3_server import POLICY, PROTOCOL, VERSION
from src.generation.adapters import TransportError

ROOT = Path(__file__).resolve().parents[1]


def generation_evidence(query="same prompt", milliseconds=2):
    return {"attempts": [{"repair_round": 0, "request": {"messages": [{"role": "user", "content": query}]},
                         "raw_response": {"usage": {"prompt_tokens": 100}, "h3_prompt": {
                             "protocol": PROTOCOL, "policy": POLICY, "server_version": VERSION,
                             "context_reset": True, "prompt_tokens": 100, "prompt_tokens_evaluated": 100,
                             "cached_prompt_tokens": 0, "prompt_eval_ms": milliseconds}}}]}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Engine:
    environment = {"hostname": "synthetic-machine", "device": "synthetic-GPU"}

    def __init__(self, clock, failures=None):
        self.clock = clock
        self.failures = failures or {}
        self.calls = 0
        self.queries = []

    def retrieve(self, query, *, trace):
        self.queries.append(query)
        for stage, duration in (("kodowanie", .001), ("wyszukiwanie", .002), ("reranking", .003)):
            with trace.measure(stage):
                self.clock.now += duration
        trace.candidates = [{"id_fragmentu": "fragment-1", "ocena_kosinusowa": .8}]
        trace.selected = [{"id_fragmentu": "fragment-1", "ocena_rerankera": 2.5}]
        return [{"id_fragmentu": "fragment-1", "tekst": "dowód", "zrodlo": "GUS", "tytul": "Źródło",
                 "published_at": "2025-01-01", "date_kind": "publikacja", "url": "https://stat.gov.pl/example/"}]

    def generate(self, claim_id, query, fragments):
        self.calls += 1
        self.clock.now += .004
        failure = self.failures.get(self.calls)
        if isinstance(failure, BaseException):
            raise failure
        return {**generation_evidence(query), "status": failure or "ok", "werdykt": None if failure else "potwierdzone",
                "uzasadnienie": None if failure else "Wynika z przekazanego fragmentu.", "cytowania": [1]}


@pytest.fixture
def config(tmp_path):
    settings = h3.load_config(ROOT / "config/h3.yaml")
    settings["journal"] = str(tmp_path / "h3.jsonl")
    return settings


@pytest.fixture
def claims(config):
    source = [{"id_twierdzenia": f"claim-{i:02d}", "tekst_twierdzenia": f"Twierdzenie {i}",
               "domena": "zdrowie" if i < 20 else "finanse", "grupa": f"https://demagog.org.pl/article-{i // 2}/"}
              for i in range(40)]
    return h3.select_claims(source, config)


def test_forty_times_five_fresh_calls_plus_warmup_and_io_outside_timer(config, claims, monkeypatch):
    clock = Clock()
    engine = Engine(clock)
    save = h3.RunJournal.save

    def slow_save(journal, row):
        clock.now += .1  # Disk writes are 10x slower than the entire fake pipeline.
        return save(journal, row)

    monkeypatch.setattr(h3.RunJournal, "save", slow_save)
    rows = h3.run_measurements(config, claims, engine, {"synthetic": True}, clock=clock)
    assert engine.calls == 201  # One discarded warmup plus all 200 measurements.
    assert len(rows) == 40
    assert sum(len(row["warmups"]) for row in rows) == 1
    for row in rows:
        assert len(row["repetitions"]) == 5
        for attempts in row["repetitions"]:
            assert len(attempts) == 1
            assert attempts[0]["czasy_ms"] == pytest.approx({"kodowanie": 1, "wyszukiwanie": 2,
                                                           "reranking": 3, "generowanie": 4, "razem": 10})
    disk = [json.loads(line) for line in Path(config["journal"]).read_text().splitlines()]
    assert disk[0]["purpose"] == "h3_latency"
    assert len(disk) == 41  # Header, then exactly one durable object per claim.
    assert all(query.startswith("Twierdzenie ") for query in engine.queries)
    assert h3.run_measurements(config, claims, engine, {"synthetic": True}, clock=clock) == rows
    assert engine.calls == 201  # Completed run never produces new measurements.


@pytest.mark.parametrize("failure", [TransportError("disconnected", retryable=True), KeyboardInterrupt()])
def test_resume_keeps_failed_attempt_and_rewarms_without_reusing_a_verdict(config, claims, failure):
    clock = Clock()
    engine = Engine(clock, failures={2: failure})  # First measured call, after warmup.
    first = h3.run_measurements(config, claims, engine, {}, clock=clock)
    attempts = [attempt for row in first for slot in row["repetitions"] for attempt in slot]
    assert len(attempts) == 1
    assert attempts[0]["status"] in {"interrupted", "transport_error"}
    assert Path(config["journal"]).exists()
    rows = h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 203  # Two warmups + one failure + 200 successful fresh executions.
    assert sum(len(row["warmups"]) for row in rows) == 2
    assert sum(len(slot) for row in rows for slot in row["repetitions"]) == 201
    assert all(slot[-1]["status"] == "ok" for row in rows for slot in row["repetitions"])


def test_structural_failure_is_not_replaced_with_a_faster_success(config, claims):
    clock = Clock()
    engine = Engine(clock, failures={2: "structural_error"})
    rows = h3.run_measurements(config, claims, engine, {}, clock=clock)
    stats = load_statistics(ROOT / "config/statystyka.yaml")
    report = h3.summarize(rows, claims, config, stats)
    assert report["outcomes"] == {"ok": 199, "structural_error": 1}
    assert report["complete"] is True
    assert report["all_closed"]["observations"] == 200
    assert report["ok_only"]["observations"] == 199
    assert report["structural_error_rate"] == 1 / 200
    assert engine.calls == 201
    h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 201


def test_failed_warmup_stops_before_measurements(config, claims):
    clock = Clock()
    engine = Engine(clock, failures={1: "transport_error"})
    rows = h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 1
    assert all(not slot for row in rows for slot in row["repetitions"])


def test_report_uses_all_five_timings_per_claim_and_both_intervals(config, claims, tmp_path):
    # Synthetic deterministic timings: one thousand ms for every stage, total
    # [6000,8000,10000,12000,14000] per claim. Across 200 measurements median
    # = 10000, P90 = 14000. Both bootstrap units retain each complete timing
    # tuple, so both median CIs are [10000,10000]: H3 is inconclusive at equality.
    rows = [{"id_twierdzenia": claim["id"], "warmups": [], "repetitions": [
        [{"status": "ok", "generation": generation_evidence(), "czasy_ms": {"kodowanie": 1000, "wyszukiwanie": 1000,
          "reranking": 1000, "generowanie": 1000, "razem": total}}]
        for total in (6000, 8000, 10000, 12000, 14000)]} for claim in claims]
    stats = load_statistics(ROOT / "config/statystyka.yaml")
    report = h3.summarize(rows, claims, config, stats)
    assert report["complete"] is True
    assert report["expected_measurements"] == 200
    assert report["stages_ms"]["razem"]["median"] == 10000
    assert report["stages_ms"]["razem"]["p90"] == 14000
    assert report["h3"] == {"classical": "inconclusive", "grouped": "inconclusive"}
    for stage in report["stages_ms"].values():
        assert stage["intervals"]["classical"]["n_claims"] == 40
        assert stage["intervals"]["grouped"]["n_groups"] == 20
        assert stage["intervals"]["grouped"]["n_resamples"] == 10000
    h3.write_report(report, tmp_path / "report")
    assert json.loads((tmp_path / "report.json").read_text()) == json.loads(json.dumps(report))
    text = (tmp_path / "report.md").read_text()
    assert "Klasyczny CI 95% mediany | Grupowy CI 95% mediany" in text


def test_selection_is_stratified_reproducible_and_rejects_duplicate_ids(config):
    rows = [{"id_twierdzenia": str(i), "tekst_twierdzenia": "tekst", "domena": "A" if i < 60 else "B",
             "grupa": f"https://demagog.org.pl/{i}/"} for i in range(100)]
    selected = h3.select_claims(rows, config)
    assert len(selected) == 40
    assert sum(row["domain"] == "A" for row in selected) == 24
    assert h3.select_claims(list(reversed(rows)), config) == selected
    with pytest.raises(ValueError, match="Duplicate"):
        h3.select_claims(rows + [rows[0]], config)
    with pytest.raises(ValueError, match="at least 40"):
        h3.select_claims(rows[:39], config)


def test_changed_environment_cannot_continue_same_h3_run(config, claims):
    clock = Clock()
    engine = Engine(clock, failures={2: "transport_error"})
    h3.run_measurements(config, claims, engine, {}, clock=clock)
    engine.environment = {**engine.environment, "hostname": "another-machine"}
    with pytest.raises(ValueError, match="changed"):
        h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 2


def test_nan_trace_is_logged_as_failure_instead_of_losing_the_error(config, claims):
    clock = Clock()
    engine = Engine(clock)
    retrieve = engine.retrieve

    def invalid(query, *, trace):
        result = retrieve(query, trace=trace)
        trace.candidates[0]["ocena_kosinusowa"] = float("nan")
        return result

    engine.retrieve = invalid
    rows = h3.run_measurements(config, claims, engine, {}, clock=clock)
    assert engine.calls == 0
    warmup = rows[0]["warmups"][0]
    assert warmup["status"] == "pipeline_error"
    assert warmup["retrieval"] is None
    json.dumps(rows, allow_nan=False)


def test_legacy_probe_flag_is_preserved_but_is_not_evidence_of_cache_control():
    class Adapter:
        def request_body(self, messages):
            return {"messages": messages}

    body = h3.UncachedAdapter(Adapter()).request_body([{"role": "user", "content": "twierdzenie"}])
    assert body == {"messages": [{"role": "user", "content": "twierdzenie"}], "cache_prompt": False}


@pytest.mark.parametrize("key,value", [("claim_count", 39), ("repetitions", 4), ("warmup_calls", 0),
                                       ("encoder_batch_size", 8), ("reranker_batch_size", 8),
                                       ("device", "cpu"), ("cache_prompt", True)])
def test_non_protocol_run_settings_are_rejected(tmp_path, key, value):
    config = yaml.safe_load((ROOT / "config/h3.yaml").read_text())
    config[key] = value
    path = tmp_path / "h3.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        h3.load_config(path)


def test_real_generator_does_not_reuse_completed_claim_for_h3(config):
    from src.generation.adapters import ModelReply
    from src.generation.config import load_config as load_generation
    from src.generation.verdict import VerdictGenerator

    class Adapter:
        calls = 0

        def request_body(self, messages):
            return {"messages": messages}

        def send(self, body):
            assert body["cache_prompt"] is False
            self.calls += 1
            # No fragments are passed below, so under a RAG configuration the
            # only verdict this answer may carry is an abstention: a decisive
            # one with nothing cited is a structural error. The point of the
            # test is resumption, not the verdict.
            return ModelReply(json.dumps({"werdykt": "nierozstrzygnięte", "uzasadnienie": "Brak fragmentów.",
                                          "cytowania": []}), raw_response={})

    adapter = Adapter()
    generation = load_generation(ROOT / "config/generation.yaml")
    generation["journal"] = config["journal"]
    engine = h3.LocalH3Engine.__new__(h3.LocalH3Engine)
    engine.generator = VerdictGenerator(generation, adapter=h3.UncachedAdapter(adapter))
    first = engine.generate("same-claim", "To samo twierdzenie", [])
    second = engine.generate("same-claim", "To samo twierdzenie", [])
    assert first["status"] == second["status"] == "ok"
    assert adapter.calls == 2
    assert not Path(config["journal"]).exists()  # Only the H3 runner owns its journal.


def test_collection_connection_uses_frozen_local_server_and_hnsw():
    from types import SimpleNamespace

    class Client:
        closed = False

        def count(self, name, *, exact):
            assert name == "korpus" and exact
            return SimpleNamespace(count=123)

        def get_collection(self, name):
            return SimpleNamespace(config=SimpleNamespace(hnsw_config=SimpleNamespace(
                model_dump=lambda: {"m": 16, "ef_construct": 100, "optional": None})))

        def close(self):
            self.closed = True

    client = Client()

    def factory(**kwargs):
        assert kwargs == {"url": "http://127.0.0.1:6333", "trust_env": False}
        return client

    frozen = {"collection": {"tryb": "serwer", "url": "http://127.0.0.1:6333", "name": "korpus",
                             "points_count": 123, "hnsw": {"m": 16, "ef_construct": 100}}}
    assert h3.connect_collection(frozen, "korpus", factory) is client
    frozen["collection"]["hnsw"]["m"] = 32
    with pytest.raises(ValueError, match="HNSW settings changed"):
        h3.connect_collection(frozen, "korpus", factory)
    assert client.closed


@pytest.mark.parametrize("changes", [{"tryb": "lokalny"}, {"url": "https://other-machine.example"},
                                     {"name": "other"}, {"hnsw": None}])
def test_formal_h3_refuses_wrong_host_local_scan_or_unknown_index(changes):
    frozen = {"collection": {"tryb": "serwer", "url": "http://127.0.0.1:6333", "name": "korpus",
                             "points_count": 123, "hnsw": {"m": 16}} | changes}

    def factory(**kwargs):
        pytest.fail("Invalid topology must fail before any client is opened")

    with pytest.raises(ValueError):
        h3.connect_collection(frozen, "korpus", factory)
