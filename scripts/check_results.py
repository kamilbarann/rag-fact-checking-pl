"""Recount the published test runs without model calls or third-party packages."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data/reports/werdykty-koncowe-20260913/report.json"
CONFIGS = ("B-LLM", "B-RAG", "G-LLM", "G-RAG")
DECISIONS = {"potwierdzone", "obalone"}


def read_rows(path, report):
    # Git may check out the archived JSONL files with Windows line endings.
    data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != report["input_files"][path]["sha256"]:
        raise ValueError(f"{path} differs from the input recorded in the verdict report")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def classify(row, gold):
    if row["status"] == "structural_error":
        return "invalid"
    if row["status"] != "ok":
        raise ValueError(f"Unexpected status for {row['id_twierdzenia']}")
    if row["werdykt"] == "nierozstrzygnięte":
        return "abstained"
    if row["werdykt"] not in DECISIONS:
        raise ValueError(f"Unexpected verdict for {row['id_twierdzenia']}")
    return "correct" if row["werdykt"] == gold else "wrong"


def read_run(name, claims, report):
    path = f"data/runs/testowy-{name.lower()}-001.jsonl"
    rows = read_rows(path, report)
    records = [row for row in rows if row["record_type"] == "claim"]
    run = {row["id_twierdzenia"]: row for row in records}
    if len(records) != len(run) or run.keys() != claims.keys():
        raise ValueError(f"{name} must contain exactly one record for each test claim")
    outcomes = {}
    for key, row in run.items():
        if (
            row["nazwa_konfiguracji"] != name
            or not row["zamkniety"]
            or not row["uwzglednic_w_metrykach"]
            or row["twierdzenie_wejsciowe"] != claims[key]["tekst_twierdzenia"]
        ):
            raise ValueError(f"Unexpected record in {name} for {key}")
        outcomes[key] = classify(row, claims[key]["werdykt_mapped"])

    counts = Counter(outcomes.values())
    correct = counts["correct"]
    decided = correct + counts["wrong"]
    metrics = report["main"]["overall"][name]
    for metric, num, den in (
        ("accuracy_all", correct, len(run)),
        ("selective_accuracy", correct, decided),
        ("abstention_rate", counts["abstained"], len(run)),
        ("accuracy_without_structural", correct, len(run) - counts["invalid"]),
    ):
        result = metrics[metric]
        if (num, den) != (result["numerator"], result["denominator"]):
            raise ValueError(f"{name} disagrees with the report on {metric}")
    return run, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", help="Inspect one test claim by its permanent ID")
    args = parser.parse_args()
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    rows = read_rows("data/eval/twierdzenia_testowe.jsonl", report)
    claims = {r["id_twierdzenia"]: r for r in rows}
    labels = Counter(r["werdykt_mapped"] for r in rows)
    if len(rows) != len(claims) or set(labels) != DECISIONS or not report["complete"]:
        raise ValueError("Expected distinct binary test claims and a complete report")
    if args.claim is not None and args.claim not in claims:
        parser.error("Unknown claim ID. See data/eval/twierdzenia_testowe.jsonl")

    runs = {name: read_run(name, claims, report) for name in CONFIGS}
    n = len(rows)
    print(f"{n} claims | Always refute: {labels['obalone']}/{n} ({labels['obalone'] / n:.1%})")
    print("Run     Correct   Wrong   Abstained   Invalid   Overall   On decisions")
    for name, (_, outcomes) in runs.items():
        c = Counter(outcomes.values())
        correct = c["correct"]
        decided = correct + c["wrong"]
        print(
            f"{name:<7}{correct:>8}{c['wrong']:>8}{c['abstained']:>12}{c['invalid']:>10}"
            f"{correct / n:>10.1%}   {correct}/{decided} ({correct / decided:.1%})"
        )

    if args.claim is not None:
        key = args.claim
        print(f"\n{key} | Reference: {claims[key]['werdykt_mapped']}")
        print(claims[key]["tekst_twierdzenia"])
        for name, (run, outcomes) in runs.items():
            row = run[key]
            detail = row["werdykt"] or row["blad"]["powod"]
            if row["cytowania"]:
                detail += f"  citations {row['cytowania']}"
            print(f"{name:<7} {outcomes[key]:<10} {detail}")


if __name__ == "__main__":
    main()
