"""Fail closed on missing prefill evidence and on repeated-prompt timing drops."""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

from src.experiments import h3_server
from src.experiments.h3_server import CAPABILITIES_PATH, MEASUREMENT_PATH, POLICY, PROTOCOL, VERSION


class CacheControlError(ValueError):
    """The observation cannot be used to support a cold-context H3 claim."""


def check_server(endpoint: str) -> dict:
    """A stock server or Ollama must fail before any formal measurements start."""
    parsed = urlsplit(endpoint)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise CacheControlError("H3 wymaga lokalnego serwera pomiarowego bez proxy.")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(parsed._replace(path=CAPABILITIES_PATH).geturl(), timeout=10) as response:
            data = json.load(response)
    except (OSError, ValueError) as error:
        raise CacheControlError("Uruchom src.experiments.h3_server: brak kontroli cache i telemetrii H3.") from error
    expected = {"protocol": PROTOCOL, "policy": POLICY, "server_version": VERSION,
                "measurement_path": MEASUREMENT_PATH, "gpu_offload": True,
                "source_sha256": hashlib.sha256(Path(h3_server.__file__).read_bytes()).hexdigest()}
    if not isinstance(data, dict) or any(data.get(key) != value for key, value in expected.items()):
        raise CacheControlError("Serwer H3 ma inna wersje, kod, polityke cache albo brak GPU offload.")
    return data


def validate_settings(value: dict) -> None:
    if not isinstance(value, dict) or set(value) != {"policy", "min_relative_median_drop", "familywise_alpha"}:
        raise ValueError("H3 requires explicit prompt cache control settings")
    if value["policy"] != POLICY:
        raise ValueError("H3 requires clearing context before every request")
    for key in ("min_relative_median_drop", "familywise_alpha"):
        number = value[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 < number < 1:
            raise ValueError(f"Invalid H3 cache control {key}")


def attach_prompt_metrics(measurement: dict) -> None:
    """Keep every raw response, including failures; only accept server prefill data."""
    if measurement["status"] not in {"ok", "structural_error"}:
        return
    try:
        records = []
        for attempt in measurement["generation"].get("attempts", []):
            if "raw_response" not in attempt:
                continue  # Transport errors have no server timing observation.
            raw = attempt["raw_response"]
            data = raw.get("h3_prompt")
            if not isinstance(data, dict):
                raise CacheControlError("Brak telemetrii czasu promptu: H3 wymaga serwera pomiarowego.")
            if (data.get("policy") != POLICY or data.get("protocol") != PROTOCOL
                    or data.get("server_version") != VERSION or data.get("context_reset") is not True):
                raise CacheControlError("Serwer nie potwierdzil czyszczenia kontekstu przed zadaniem.")
            prompt_tokens = raw.get("usage", {}).get("prompt_tokens")
            if (type(prompt_tokens) is not int or prompt_tokens <= 0
                    or any(type(data.get(key)) is not int for key in
                           ("prompt_tokens", "prompt_tokens_evaluated", "cached_prompt_tokens"))
                    or data["prompt_tokens"] != prompt_tokens
                    or data["prompt_tokens_evaluated"] != prompt_tokens
                    or data["cached_prompt_tokens"] != 0):
                raise CacheControlError("Podejrzenie cache: nie przeliczono wszystkich tokenow promptu.")
            duration = data.get("prompt_eval_ms")
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                raise CacheControlError("Brak poprawnego czasu przetwarzania promptu po stronie serwera.")
            messages = attempt["request"]["messages"]
            digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            records.append({**data, "prompt_sha256": digest, "repair_round": attempt["repair_round"]})
        initial = [record for record in records if record["repair_round"] == 0]
        if not initial:
            raise CacheControlError("Brak czasu pierwszego promptu; nie zastepujemy go czasem generowania.")
        measurement["prompt_metrics"] = {**initial[0], "requests": records}
    except (CacheControlError, KeyError, TypeError, AttributeError) as error:
        measurement.pop("prompt_metrics", None)
        measurement.update(status="cache_error", error=f"H3 przerwane: {error}")


def compare_prefill(rows: list[dict], claims: list[dict], config: dict, repetition: int) -> dict:
    """Compare round 1 to rounds 2..k only after a complete paired round.

The one-sided exact sign test operates on article groups, not correlated
claims. Bonferroni covers the four predeclared looks. The relative median
drop is a separate operational effect-size threshold, not a p-value.
"""
    settings = config["prompt_cache_control"]
    by_id = {row["id_twierdzenia"]: row for row in rows}
    base_times, later_times = [], []
    group_differences = defaultdict(list)
    result = {"repetition": repetition + 1, "status": "not_ready"}
    for claim in claims:
        slots = by_id[claim["id"]]["repetitions"][:repetition + 1]
        if len(slots) != repetition + 1 or any(not slot or slot[-1]["status"] not in {"ok", "structural_error"} for slot in slots):
            return result
        metrics = [slot[-1].get("prompt_metrics") for slot in slots]
        if any(not isinstance(item, dict) for item in metrics):
            return {**result, "status": "failed", "reason": "Brak czasu promptu w skonczonym pomiarze."}
        if any(type(item.get("prompt_eval_ms")) not in (int, float)
               or not math.isfinite(item["prompt_eval_ms"]) or item["prompt_eval_ms"] <= 0
               or not isinstance(item.get("prompt_sha256"), str) for item in metrics):
            return {**result, "status": "failed", "reason": "Niepoprawne dane czasu lub skrotu promptu."}
        if any(item["prompt_sha256"] != metrics[0]["prompt_sha256"] for item in metrics[1:]):
            return {**result, "status": "failed", "reason": "Prompt zmienil sie miedzy powtorzeniami; porownanie czasu nie jest sparowane."}
        first = metrics[0]["prompt_eval_ms"]
        later = [item["prompt_eval_ms"] for item in metrics[1:]]
        base_times.append(first)
        later_times.extend(later)
        group_differences[claim["group"]].append(median(later) - first)
    differences = [median(values) for values in group_differences.values()]
    decreases = sum(value < 0 for value in differences)
    non_ties = sum(value != 0 for value in differences)
    p_value = sum(math.comb(non_ties, k) for k in range(decreases, non_ties + 1)) / 2**non_ties
    first_median, later_median = median(base_times), median(later_times)
    relative_drop = 1 - later_median / first_median
    alpha = settings["familywise_alpha"] / (config["repetitions"] - 1)
    failed = relative_drop >= settings["min_relative_median_drop"] and p_value <= alpha
    return {**result, "status": "failed" if failed else "passed", "n_claims": len(claims),
            "n_groups": len(differences), "groups_decreased": decreases, "non_tied_groups": non_ties,
            "first_median_ms": first_median, "later_median_ms": later_median,
            "relative_median_drop": relative_drop, "p_value": p_value, "alpha_per_look": alpha,
            "reason": "Podejrzenie cache: istotny spadek mediany czasu przetwarzania promptu. H3 przerwane."
                      if failed else None}


def cache_failure(rows: list[dict]) -> str | None:
    for row in rows:
        for check in row.get("cache_checks", []):
            if check["status"] == "failed":
                return check["reason"]
        for attempt in row["warmups"] + [a for slot in row["repetitions"] for a in slot]:
            if attempt["status"] == "cache_error":
                return attempt["error"]
    return None


def record_check(row: dict, check: dict) -> None:
    if check["status"] != "not_ready" and check not in row.setdefault("cache_checks", []):
        row["cache_checks"].append(check)
