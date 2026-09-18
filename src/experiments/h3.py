"""Dedicated sequential latency experiment: 40 claims, five fresh repetitions.

    uv run python -m src.experiments.h3 --config config/h3.yaml

Model loading, warmup and journal I/O are outside the measured interval. Every
measurement executes encoding, retrieval, reranking and verdict generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit

import yaml

from src.evaluation.statystyka import StatisticsConfig, bootstrap_report, load_config as load_statistics
from src.experiments.freeze import git, sha256, verify_freeze
from src.experiments.h3_cache import (attach_prompt_metrics, cache_failure, check_server,
                                      compare_prefill, record_check, validate_settings)
from src.experiments.h3_server import MEASUREMENT_PATH, VERSION as SERVER_VERSION
from src.generation.adapters import TransportError, create_adapter
from src.generation.config import load_config as load_generation
from src.generation.verdict import VerdictGenerator, utc_now
from src.pipeline.contracts import RetrievalTrace
from src.pipeline.journal import RunJournal

STAGES = ("kodowanie", "wyszukiwanie", "reranking", "generowanie", "razem")
CLOSED_OUTCOMES = {"ok", "structural_error"}


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected = {"run_id", "claims_file", "fields", "claim_count", "repetitions", "warmup_calls", "seed",
                "threshold_ms", "device", "encoder_batch_size", "reranker_batch_size", "cache_prompt",
                "generation_config", "retrieval_config", "statistics_config", "freeze_manifest", "journal", "report",
                "prompt_cache_control"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError("Unknown or missing H3 settings")
    for key, value in (("claim_count", 40), ("repetitions", 5), ("warmup_calls", 1),
                       ("encoder_batch_size", 1), ("reranker_batch_size", 1), ("threshold_ms", 10000)):
        if type(config[key]) is not int or config[key] != value:
            raise ValueError(f"H3 requires {key}={value}")
    if type(config["seed"]) is not int or config["seed"] < 0 or config["cache_prompt"] is not False:
        raise ValueError("H3 requires a nonnegative seed and cache_prompt=false")
    for key in expected - {"claim_count", "repetitions", "warmup_calls", "seed", "threshold_ms",
                           "encoder_batch_size", "reranker_batch_size", "cache_prompt", "fields", "prompt_cache_control"}:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"H3 requires nonempty {key}")
    if (not isinstance(config["fields"], dict) or set(config["fields"]) != {"id", "text", "domain", "group"}
            or any(not isinstance(v, str) or not v for v in config["fields"].values())):
        raise ValueError("H3 input field mapping is required")
    if config["device"] != "mps" and not config["device"].startswith("cuda:"):
        raise ValueError("H3 requires a GPU device, not a CPU fallback")
    validate_settings(config["prompt_cache_control"])
    return config


def select_claims(rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, str]]:
    """Largest-remainder allocation preserves domain proportions up to rounding."""
    fields = config["fields"]
    normalized = []
    for row in rows:
        claim = {key: row[fields[key]] for key in fields}
        if any(not isinstance(value, str) or not value.strip() for value in claim.values()):
            raise ValueError("H3 candidates need id, text, domain and article URL")
        group = urlsplit(claim["group"])
        if (group.scheme not in {"http", "https"} or not group.hostname or group.fragment
                or group.username or group.password or claim["group"] != claim["group"].strip()):
            raise ValueError("Independence group must be the article URL")
        normalized.append(claim)
    if len({row["id"] for row in normalized}) != len(normalized):
        raise ValueError("Duplicate H3 claim ID")
    count = config["claim_count"]
    if len(normalized) < count:
        raise ValueError(f"H3 requires at least {count} candidate claims")
    strata: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sorted(normalized, key=lambda row: row["id"]):
        strata[row["domain"]].append(row)
    quotas = {domain: count * len(items) // len(normalized) for domain, items in strata.items()}
    order = sorted(strata, key=lambda d: (-(count * len(strata[d]) % len(normalized)), d))
    for domain in order[:count - sum(quotas.values())]:
        quotas[domain] += 1
    rng = random.Random(config["seed"])
    chosen = [row for domain in sorted(strata) for row in rng.sample(strata[domain], quotas[domain])]
    return sorted(chosen, key=lambda row: row["id"])


class H3Engine(Protocol):
    environment: dict[str, Any]

    def retrieve(self, query: str, *, trace: RetrievalTrace) -> list[dict[str, Any]]: ...

    def generate(self, claim_id: str, query: str, fragments: list[dict[str, Any]]) -> dict[str, Any]: ...


class UncachedAdapter:
    """Legacy probe flag, ignored by Ollama/Python server; NOT a formal H3 control."""

    def __init__(self, adapter: Any):
        self.adapter = adapter

    def request_body(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return {**self.adapter.request_body(messages), "cache_prompt": False}

    def send(self, body: dict[str, Any]) -> Any:
        return self.adapter.send(body)


def connect_collection(frozen: dict[str, Any], name: str, factory: Callable[..., Any]) -> Any:
    """Use the frozen server on this host, never silently substitute local scan."""
    collection = frozen["collection"]
    if collection.get("tryb") != "serwer":
        raise ValueError("Formal H3 requires Qdrant server mode with HNSW, not a local full scan")
    parsed = urlsplit(collection["url"])
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("H3 Qdrant server must run on this machine, on a loopback URL")
    if collection["name"] != name or not collection.get("hnsw"):
        raise ValueError("Frozen collection name and HNSW settings are required")
    client = factory(url=collection["url"], trust_env=False)
    try:
        if client.count(name, exact=True).count != collection["points_count"]:
            raise ValueError("Collection size changed after the freeze")
        current = client.get_collection(name).config.hnsw_config.model_dump()
        if {key: value for key, value in current.items() if value is not None} != collection["hnsw"]:
            raise ValueError("HNSW settings changed after the freeze")
    except BaseException:
        client.close()
        raise
    return client


class LocalH3Engine:
    """Read existing model/retrieval components without changing their modules."""

    def __init__(self, config: dict[str, Any], frozen: dict[str, Any], *,
                 require_prompt_cache_control: bool = True):
        import torch
        from qdrant_client import QdrantClient
        from src.index.buduj import Encoder
        from src.retrieval.wyszukiwanie import Reranker

        self.config = config
        generation = load_generation(config["generation_config"])
        model = generation["models"][generation["model_profile"]]
        if model["provider"] != "bielik" or not generation["retrieval"]:
            raise ValueError("H3 is defined for local Bielik with full RAG")
        if urlsplit(model["endpoint"]).hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("H3 generation must run on this machine")
        cache_control = None
        if require_prompt_cache_control:
            validate_settings(config["prompt_cache_control"])
            if model["deployment"]["server_version"] != SERVER_VERSION:
                raise ValueError(f"Formal H3 requires the instrumented {SERVER_VERSION} server")
            cache_control = check_server(model["endpoint"])
            # Only this engine uses the measured route; generation YAML and
            # the ordinary evaluation endpoint remain exactly as configured.
            model["endpoint"] = urlsplit(model["endpoint"])._replace(path=MEASUREMENT_PATH).geturl()
        self.retrieval = yaml.safe_load(Path(config["retrieval_config"]).read_text(encoding="utf-8"))
        if (self.retrieval["pula_kandydatow"], self.retrieval["do_promptu"],
                self.retrieval["max_fragmentow_z_dokumentu"]) != (20, 5, 2):
            raise ValueError("Unexpected H3 retrieval protocol")
        device = config["device"]
        if device.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise ValueError("Configured CUDA device is unavailable")
            torch.cuda.set_device(device)
            self.synchronize = lambda: torch.cuda.synchronize(device)
            gpu = torch.cuda.get_device_name(device)
        else:
            if not torch.backends.mps.is_available():
                raise ValueError("Configured MPS device is unavailable")
            self.synchronize = torch.mps.synchronize
            gpu = "Apple Metal/MPS"
        self.encoder = Encoder(device=device, batch=config["encoder_batch_size"])
        spec = self.retrieval["reranking"]
        self.reranker = Reranker(spec["model"], device, int(spec["max_dlugosc_pary"]),
                                 config["reranker_batch_size"])
        for role, loaded in (("embedding", self.encoder.model), ("reranker", self.reranker.model)):
            if getattr(loaded.config, "_commit_hash", None) != frozen["models"][role]["version"]:
                raise ValueError(f"Loaded {role} weights differ from the frozen Hugging Face revision")
        self.collection = frozen["collection"]["name"]
        self.client = connect_collection(frozen, self.retrieval["kolekcja"], QdrantClient)
        generation.update(run_id=config["run_id"], journal=config["journal"])
        adapter = create_adapter(generation)
        adapter.session.trust_env = False  # Keep loopback traffic out of HTTP proxies.
        self.generator = VerdictGenerator(generation, adapter=adapter if require_prompt_cache_control
                                           else UncachedAdapter(adapter))
        self.environment = {"hostname": platform.node(), "platform": platform.platform(),
                            "python": platform.python_version(), "torch": torch.__version__,
                            "device": device, "gpu": gpu, "model": model,
                            "encoder_batch_size": 1, "reranker_batch_size": 1,
                            "cache_prompt": False, "prompt_cache_control": cache_control,
                            "collection": frozen["collection"]}

    def retrieve(self, query: str, *, trace: RetrievalTrace) -> list[dict[str, Any]]:
        from qdrant_client.models import SearchParams
        from src.retrieval.wyszukiwanie import Candidate, select, to_fragment

        self.synchronize()
        with trace.measure("kodowanie"):
            vector = self.encoder.encode([query], where="h3")[0].tolist()
            self.synchronize()
        with trace.measure("wyszukiwanie"):
            ef = self.retrieval.get("hnsw_ef")
            params = SearchParams(hnsw_ef=int(ef)) if ef else None
            points = self.client.query_points(collection_name=self.collection, query=vector,
                                               limit=20, search_params=params).points
            pool = [Candidate(to_fragment(point.payload), float(point.score)) for point in points]
            trace.candidates = [{"id_fragmentu": c.fragment.id_fragmentu, "ocena_kosinusowa": c.wynik_gesty}
                                for c in pool]
        with trace.measure("reranking"):
            scores = self.reranker.score(query, [c.fragment.tekst for c in pool]) if pool else []
            for candidate, score in zip(pool, scores, strict=True):
                candidate.wynik_rerankingu = score
            chosen = select(pool, 5, 2)
            self.synchronize()
            trace.selected = [{"id_fragmentu": c.fragment.id_fragmentu, "ocena_rerankera": c.wynik_rerankingu}
                              for c in chosen]
            fragments = [vars(c.fragment) for c in chosen]
        return fragments

    def generate(self, claim_id: str, query: str, fragments: list[dict[str, Any]]) -> dict[str, Any]:
        # Every repetition is fresh; no completed-result journal or checkpoint reuse.
        return self.generator.generate_record(claim_id, query, fragments)

    def close(self) -> None:
        self.client.close()


def measure(engine: H3Engine, claim: dict[str, str], clock: Callable[[], float]) -> dict[str, Any]:
    trace = RetrievalTrace(clock=clock)
    result: dict[str, Any] = {"started_at": utc_now(), "status": "in_progress", "generation": None}
    started = clock()  # Immediately before the submitted claim enters processing.
    generation_started = None
    try:
        query = " ".join(unicodedata.normalize("NFC", claim["text"]).split())
        fragments = engine.retrieve(query, trace=trace)
        trace.validate(fragments)
        generation_started = clock()
        generated = engine.generate(claim["id"], query, fragments)
        result.update(status=generated["status"], generation=generated)
        if result["status"] not in {"ok", "structural_error", "transport_error"}:
            raise ValueError("Unknown generation outcome")
        if result["status"] == "ok" and (not generated.get("werdykt") or not generated.get("uzasadnienie")):
            raise ValueError("H3 success requires both a verdict and an explanation")
    except BaseException as exc:
        kind = ("transport_error" if isinstance(exc, TransportError) else
                "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "pipeline_error")
        result.update(status=kind, error=f"{type(exc).__name__}: {exc}")
    finished = clock()  # Verdict, explanation and structural parsing are available.
    timings = {**trace.timings_ms, "generowanie": None if generation_started is None else
               (finished - generation_started) * 1000, "razem": (finished - started) * 1000}
    values = [value for key, value in timings.items() if key != "razem" and value is not None]
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values + [timings["razem"]])
            or sum(values) > timings["razem"] + 1):
        result.update(status="pipeline_error", error="Stage timings exceed the measured total")
        timings = {key: v if type(v) in (int, float) and math.isfinite(v) and v >= 0 else None
                   for key, v in timings.items()}
    snapshot = trace.snapshot()
    try:
        json.dumps(snapshot, allow_nan=False)
    except (TypeError, ValueError):
        result["invalid_retrieval_diagnostics"] = repr(snapshot)
        snapshot = None
    result.update(czasy_ms=timings, retrieval=snapshot, finished_at=utc_now())
    return result


def run_measurements(config: dict[str, Any], claims: list[dict[str, str]], engine: H3Engine,
                     provenance: dict[str, Any], *, clock: Callable[[], float] = time.perf_counter,
                     purpose: str = "h3_latency") -> list[dict[str, Any]]:
    if len(claims) != config["claim_count"] or len({c["id"] for c in claims}) != len(claims):
        raise ValueError("H3 needs exactly forty distinct selected claims")
    controlled = purpose in {"h3_latency", "h3_cuda_technical_probe"}
    if controlled:
        validate_settings(config["prompt_cache_control"])
    header = {"record_type": "run", "purpose": purpose, "schema_version": 1,
              "id_przebiegu": config["run_id"], "config": config, "selected_claims": claims,
              "environment": engine.environment, "provenance": provenance}
    journal = RunJournal(config["journal"], header)
    with journal.transaction():
        rows = {}
        for claim in claims:
            rows[claim["id"]] = journal.get(config["run_id"], claim["id"]) or {
                "record_type": "claim", "id_przebiegu": config["run_id"], "id_twierdzenia": claim["id"],
                "warmups": [], "repetitions": [[] for _ in range(config["repetitions"])],
            }
        closed = CLOSED_OUTCOMES
        if controlled:
            # Revalidate durable responses, including a round whose last save
            # succeeded just before a crash prevented the comparison save.
            for row in rows.values():
                for attempt in row["warmups"] + [a for slot in row["repetitions"] for a in slot]:
                    attach_prompt_metrics(attempt)
            for repetition in range(1, config["repetitions"]):
                check = compare_prefill(list(rows.values()), claims, config, repetition)
                record_check(rows[claims[0]["id"]], check)
                if check["status"] == "failed":
                    break
            if cache_failure(list(rows.values())):
                for row in rows.values():
                    journal.save(row)
                return list(rows.values())
        if all(attempts and attempts[-1]["status"] in closed
               for row in rows.values() for attempts in row["repetitions"]):
            return list(rows.values())
        # Each resumed process warms the entire pipeline again; discarded calls
        # are logged separately and never reduce the planned 40 * 5 observations.
        warm_row = rows[claims[0]["id"]]
        warm_row["warmups"].append({"status": "in_progress", "started_at": utc_now()})
        journal.save(warm_row)
        warm_row["warmups"][-1] = measure(engine, claims[0], clock)
        if controlled:
            attach_prompt_metrics(warm_row["warmups"][-1])
        journal.save(warm_row)
        if warm_row["warmups"][-1]["status"] != "ok":
            return list(rows.values())
        rng = random.Random(config["seed"])
        for repetition in range(config["repetitions"]):
            order = claims.copy()
            rng.shuffle(order)
            for claim in order:
                row = rows[claim["id"]]
                attempts = row["repetitions"][repetition]
                if attempts and attempts[-1]["status"] in closed:
                    continue
                if attempts and attempts[-1]["status"] == "in_progress":
                    attempts[-1]["status"] = "interrupted"
                attempts.append({"status": "in_progress", "started_at": utc_now()})
                journal.save(row)
                attempts[-1] = measure(engine, claim, clock)
                if controlled:
                    attach_prompt_metrics(attempts[-1])
                journal.save(row)  # Every repetition survives a later interruption.
                print(f"{claim['id']} {repetition + 1}/{config['repetitions']}: {attempts[-1]['status']}", flush=True)
                if attempts[-1]["status"] not in closed:
                    return list(rows.values())
            if controlled and repetition > 0:
                check = compare_prefill(list(rows.values()), claims, config, repetition)
                record_check(warm_row, check)
                journal.save(warm_row)
                if check["status"] == "failed":
                    return list(rows.values())
        return list(rows.values())


def latency_summary(rows: list[dict[str, Any]], expected: int) -> dict[str, Any]:
    """Closed service completions, including the entire configured repair time.

    A repetition's latest durable attempt is the observation. Earlier interrupted
    or transport attempts remain in the journal; resuming repeats them in full.
    Cache failures anywhere in that history invalidate timing inference.
    """
    for row in rows:
        for attempt in row["warmups"] + [a for slot in row["repetitions"] for a in slot]:
            attach_prompt_metrics(attempt)
    latest = [slot[-1] for row in rows for slot in row["repetitions"] if slot]
    outcomes = Counter(slot[-1]["status"] if slot else "missing"
                       for row in rows for slot in row["repetitions"])
    failure = cache_failure(rows)
    closed = [a for a in latest if a["status"] in CLOSED_OUTCOMES]
    for attempt in closed:
        timings = attempt["czasy_ms"]
        if (set(timings) != set(STAGES)
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in timings.values())
                or sum(timings[k] for k in STAGES[:-1]) > timings["razem"] + 1):
            raise ValueError("Invalid H3 stage timings")

    def aggregate(attempts):
        stages = {}
        for stage in STAGES:
            values = [a["czasy_ms"][stage] for a in attempts]
            stages[stage] = {"median": median(values) if values else None,
                             "p90": (quantiles(values, n=10, method="inclusive")[8]
                                     if len(values) > 1 else values[0] if values else None)}
        return {"observations": len(attempts), "stages_ms": stages}

    usable = closed if failure is None else []
    structural = sum(a["status"] == "structural_error" for a in usable)
    return {"observation_rule": "closed_service_completion_ok_or_structural_error",
            "complete": expected > 0 and len(closed) == expected and len(latest) == expected
                        and sum(outcomes.values()) == expected and failure is None,
            "expected_measurements": expected, "outcomes": dict(outcomes),
            "all_closed": aggregate(usable),
            "ok_only": aggregate([a for a in usable if a["status"] == "ok"]),
            "structural_errors": structural,
            "structural_error_rate": structural / len(usable) if usable else None,
            "cache_failure": failure}


def summarize(rows: list[dict[str, Any]], claims: list[dict[str, str]], config: dict[str, Any],
              statistics_config: StatisticsConfig) -> dict[str, Any]:
    by_id = {row["id_twierdzenia"]: row for row in rows}
    if (len(by_id) != len(rows) or set(by_id) != {c["id"] for c in claims}
            or len(claims) != config["claim_count"]
            or any(len(row["repetitions"]) != config["repetitions"] for row in rows)):
        raise ValueError("H3 summary requires one row per planned claim and five repetition slots")
    for row in rows:
        for attempt in row["warmups"] + [a for slot in row["repetitions"] for a in slot]:
            attach_prompt_metrics(attempt)
    checks = [compare_prefill(rows, claims, config, repetition)
              for repetition in range(1, config["repetitions"])]
    for check in checks:
        if check["status"] == "failed":
            record_check(rows[0], check)
    reason = cache_failure(rows) or next((c["reason"] for c in checks if c["status"] == "failed"), None)
    expected = config["claim_count"] * config["repetitions"]
    aggregates = latency_summary(rows, expected)
    complete = aggregates["complete"] and reason is None
    report: dict[str, Any] = {**aggregates, "purpose": "h3_latency", "id_przebiegu": config["run_id"],
                            "complete": complete, "expected_measurements": expected,
                            "confidence_level": statistics_config.confidence_level,
                            "stages_ms": {},
                            "warmups_excluded": sum(len(row["warmups"]) for row in rows)}
    report["prompt_cache_control"] = {"settings": config["prompt_cache_control"], "checks": checks,
                                      "failure_reason": reason}
    if reason:
        report["h3"] = "invalid_cache_control_no_inference"
        return report
    if not complete:
        report["h3"] = "incomplete_no_inference"
        return report
    groups = {claim["id"]: claim["group"] for claim in claims}
    for stage in STAGES:
        observations = {key: tuple(attempts[-1]["czasy_ms"][stage] for attempts in row["repetitions"])
                        for key, row in by_id.items()}
        values = [value for timings in observations.values() for value in timings]
        intervals = bootstrap_report(observations, lambda sample: median([v for timings in sample for v in timings]),
                                     groups=groups, config=statistics_config)
        report["stages_ms"][stage] = {"median": median(values), "p90": quantiles(values, n=10, method="inclusive")[8],
                                      "intervals": intervals.to_dict()}
    total = report["stages_ms"]["razem"]["intervals"]
    report["prompt_prefill_median_ms"] = median(slot[-1]["prompt_metrics"]["prompt_eval_ms"]
                                                for row in rows for slot in row["repetitions"])
    report["h3"] = {}
    for variant, interval in total.items():
        report["h3"][variant] = ("undefined" if interval["status"] != "ok" else
                                 "supported" if interval["ci_high"] < config["threshold_ms"] else
                                 "not_supported" if interval["ci_low"] > config["threshold_ms"] else "inconclusive")
    return report


def write_report(report: dict[str, Any], prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    level = 100 * report["confidence_level"]
    lines = ["# Pomiar opóźnienia H3", "", f"Przebieg: `{report['id_przebiegu']}`.",
             f"Kompletny: {report['complete']}. Wyniki prób: `{report['outcomes']}`.",
             f"Wyłączone wywołania rozgrzewające: {report['warmups_excluded']}.", "",
             f"| Etap | Mediana ms | P90 ms | Klasyczny CI {level:g}% mediany | Grupowy CI {level:g}% mediany |",
             "|---|---:|---:|---|---|"]
    for stage, result in report["stages_ms"].items():
        intervals = [result["intervals"][kind] for kind in ("classical", "grouped")]
        text = [f"[{v['ci_low']:.3f}, {v['ci_high']:.3f}]" if v["status"] == "ok" else "nieokreślony"
                for v in intervals]
        lines.append(f"| {stage} | {result['median']:.3f} | {result['p90']:.3f} | {text[0]} | {text[1]} |")
    lines += ["", f"Ocena progu H3: `{report['h3']}`."]
    lines += ["", "Wartość podstawowa obejmuje wszystkie zamknięte zakończenia obsługi:",
              "`ok` i trwałe `structural_error`, wraz z czasem próby naprawy.",
              f"Odsetek błędów strukturalnych: {report['structural_error_rate']} "
              f"({report['structural_errors']}/{report['all_closed']['observations']}).",
              "", "Dekompozycja wyłącznie `ok` (bez osobnego rozstrzygania H3):", "",
              "| Etap | Mediana ms | P90 ms |", "|---|---:|---:|"]
    for stage, values in report["ok_only"]["stages_ms"].items():
        lines.append(f"| {stage} | {values['median']} | {values['p90']} |")
    control = report.get("prompt_cache_control", {})
    if control.get("failure_reason"):
        lines += ["", control["failure_reason"]]
    if "prompt_prefill_median_ms" in report:
        lines += ["", f"Mediana czasu przetwarzania promptu: {report['prompt_prefill_median_ms']:.3f} ms."]
    for check in control.get("checks", []):
        if "first_median_ms" in check:
            lines += [f"Okrążenie {check['repetition']}: mediana pierwszych promptów "
                      f"{check['first_median_ms']:.3f} ms, kolejnych {check['later_median_ms']:.3f} ms; "
                      f"p={check['p_value']:.6g}, próg={check['alpha_per_look']:.6g}, {check['status']}."]
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/h3.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    if args.config.resolve().relative_to(root).as_posix() not in json.loads(Path(config["freeze_manifest"]).read_text())["files"]:
        raise ValueError("H3 configuration must be part of the freeze")
    frozen = verify_freeze(root, Path(config["freeze_manifest"]))
    path = Path(config["claims_file"])
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle)) if path.suffix == ".csv" else [json.loads(line) for line in handle if line.strip()]
    claims = select_claims(rows, config)
    provenance = {"freeze_sha256": sha256(Path(config["freeze_manifest"])), "commit": frozen["commit"],
                  "claims_sha256": sha256(path), "domain_counts": dict(Counter(c["domain"] for c in claims))}
    engine = LocalH3Engine(config, frozen)
    try:
        rows = run_measurements(config, claims, engine, provenance)
    finally:
        engine.close()
    report = summarize(rows, claims, config, load_statistics(Path(config["statistics_config"])))
    report["provenance"] = provenance
    report["environment"] = engine.environment
    write_report(report, Path(config["report"]))
    if not report["complete"]:
        raise SystemExit(report["prompt_cache_control"]["failure_reason"] or
                         "H3 incomplete: inspect the dedicated journal before resuming")


if __name__ == "__main__":
    main()
