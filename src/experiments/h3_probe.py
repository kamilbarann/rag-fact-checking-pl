"""Five pilot claims twice: a live apparatus check, never formal H3 inference.

    uv run python -m src.experiments.h3_probe data/runs/h3-probe-20260908

The first invocation captures inputs in the artifact directory; invoking the
same command resumes. Production configuration, prompts and freeze checks are
not changed. Send SIGINT to the worker to exercise real interrupted generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import time
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import median

import yaml

from src.experiments.h3 import LocalH3Engine, STAGES, load_config, run_measurements
from src.experiments.freeze import git, sha256
from src.generation.verdict import utc_now

PURPOSE = "h3_apparatus_check"


def read_local_json(url: str) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=10) as response:
        return json.load(response)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(directory: Path) -> dict:
    """Capture only pilot inputs and actual local metadata, without a Git tag."""
    from qdrant_client import QdrantClient

    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / "inputs.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        for name, expected in plan["provenance"]["input_sha256"].items():
            if sha256(Path(name)) != expected:
                raise ValueError(f"Probe input changed: {name}")
        return plan
    config = load_config(Path("config/h3.yaml"))
    generation = yaml.safe_load(Path("config/generation_kontrolny.yaml").read_text())
    retrieval = yaml.safe_load(Path("config/wyszukiwanie.yaml").read_text())
    version = read_local_json("http://127.0.0.1:11434/api/version")["version"]
    profile = generation["models"]["bielik"]
    profile["deployment"]["server_version"] = f"ollama=={version}"
    for role, source in generation["prompts"].items():
        destination = directory / Path(source).name
        destination.write_bytes(Path(source).read_bytes())
        generation["prompts"][role] = str(destination)
    for name, value in (("generation", generation), ("retrieval", retrieval)):
        (directory / f"{name}.yaml").write_text(yaml.safe_dump(value, allow_unicode=True), encoding="utf-8")
    with Path("data/pilot/probka_30.csv").open() as handle:
        pilot = list(csv.DictReader(handle))[:5]
    with Path("data/pilot/klucz_30.csv").open() as handle:
        key = {row["id_twierdzenia"]: row for row in csv.DictReader(handle)}
    claims = [{"id": row["id_twierdzenia"], "text": row["tekst_twierdzenia"],
               "domain": key[row["id_twierdzenia"]]["domains"],
               "group": key[row["id_twierdzenia"]]["url"]} for row in pilot]
    if len(claims) != 5 or len({row["id"] for row in claims}) != 5:
        raise ValueError("Five distinct pilot claims are required")
    config.update(run_id=directory.name, claim_count=5, repetitions=2, device="mps",
                  generation_config=str(directory / "generation.yaml"),
                  retrieval_config=str(directory / "retrieval.yaml"),
                  journal=str(directory / "journal.jsonl"), report=str(directory / "report"))
    config.pop("freeze_manifest")
    config["claims_file"] = "data/pilot/probka_30.csv"
    client = QdrantClient(url="http://127.0.0.1:6333", trust_env=False)
    try:
        collection = client.get_collection(retrieval["kolekcja"])
        count = client.count(retrieval["kolekcja"], exact=True).count
        hnsw = {k: v for k, v in collection.config.hnsw_config.model_dump().items() if v is not None}
    finally:
        client.close()
    revisions = yaml.safe_load(Path("config/zamrozenie.yaml").read_text())["models"]
    reference = {"collection": {"tryb": "serwer", "url": "http://127.0.0.1:6333",
                                "name": retrieval["kolekcja"], "points_count": count, "hnsw": hnsw},
                 "models": {role: {"version": revisions[role]["revision"]}
                            for role in ("embedding", "reranker")}}
    # This is an observed reference for the same live-engine checks, not a
    # freeze manifest. No verify_freeze, tag or formal H3 summary is invoked.
    files = [*directory.glob("*.yaml"), *directory.glob("*.md"),
             Path("data/pilot/probka_30.csv"), Path("data/pilot/klucz_30.csv")]
    plan = {"purpose": PURPOSE, "prepared_at": utc_now(), "config": config, "claims": claims,
            "reference": reference, "provenance": {"purpose": PURPOSE, "frozen": False,
                "commit": git(Path.cwd(), "rev-parse", "HEAD"),
                "selection": "first_five_rows_of_pilot_30_no_verdict_selection",
                "input_sha256": {str(path): sha256(path) for path in files},
                "h3_source_sha256": sha256(Path("src/experiments/h3.py"))}}
    write_json(plan_path, plan)
    return plan


def report(rows: list[dict], plan: dict) -> dict:
    attempts = [slot[-1] for row in rows for slot in row["repetitions"] if slot]
    finished = [attempt for attempt in attempts if attempt["status"] in {"ok", "structural_error"}]
    warmups = [warmup for row in rows for warmup in row["warmups"]]
    return {"purpose": PURPOSE, "formal_h3_inference": False,
            "expected_measurements": 10, "closed_measurements": len(finished),
            "outcomes": dict(Counter(attempt["status"] for attempt in attempts)),
            "warmups_excluded": len(warmups),
            "warmup_totals_ms": [warmup.get("czasy_ms", {}).get("razem") for warmup in warmups],
            "stage_medians_ms": {stage: median(a["czasy_ms"][stage] for a in finished)
                                 for stage in STAGES} if finished else {},
            "interrupted_attempts": [
                {"claim": row["id_twierdzenia"], "repetition": number + 1, "attempts": slot}
                for row in rows for number, slot in enumerate(row["repetitions"])
                if any(attempt["status"] in {"interrupted", "in_progress"} for attempt in slot)],
            "provenance": plan["provenance"],
            "limitation": "Ollama ignores llama.cpp cache_prompt=false; this probe is not a cold-KV H3 result."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    plan = prepare(directory)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    (directory / "worker.pid").write_text(str(os.getpid()))
    started = time.perf_counter()
    engine = LocalH3Engine(plan["config"], plan["reference"], require_prompt_cache_control=False)
    engine.environment.update(purpose=PURPOSE, cache_prompt_effective="unsupported_by_ollama",
                              hnsw_ef=engine.retrieval.get("hnsw_ef"))
    with (directory / "sessions.jsonl").open("a") as handle:
        handle.write(json.dumps({"pid": os.getpid(), "at": utc_now(),
                                 "model_loading_ms": (time.perf_counter() - started) * 1000}) + "\n")
    try:
        rows = run_measurements(plan["config"], plan["claims"], engine, plan["provenance"], purpose=PURPOSE)
    finally:
        engine.close()
    result = report(rows, plan)
    write_json(directory / "report.json", result)
    print(json.dumps({k: result[k] for k in ("closed_measurements", "outcomes", "warmups_excluded",
                                            "stage_medians_ms")}), flush=True)
    if result["closed_measurements"] != 10:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
