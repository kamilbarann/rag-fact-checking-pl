"""Metrics of section 2.4: retrieval, verdicts and faithfulness.

    python -m src.evaluation.metryki --co hit
    python -m src.evaluation.metryki --co werdykty
    python -m src.evaluation.metryki --co wiernosc

Points 26 to 28. Everything here reads journals: the judge's journal for the
retrieval and faithfulness metrics, the generation journals for the verdicts.
Nothing calls a model and nothing re-runs the pipeline, exactly as section 2.4
requires, so a metric can be recomputed without paying for a run again.

The denominators are the substance of this module and each is stated in the
docstring of the function that applies it. They are not interchangeable and the
difference between two of them is the difference between a system that abstains
and a system that is wrong.

**No metric is computed on the test part.** The part is selected by name in the
configuration and the tool refuses to run on the test part until the frozen flag
is set, because before the configuration is frozen the test part does not exist.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from src.evaluation import statystyka

CONFIG_PATH = Path("config/ewaluacja.yaml")
STATISTICS_CONFIG = Path("config/statystyka.yaml")

# The verdict scale adopted for the study and the unchanged generation parser. An abstention is a
# deliberate refusal to decide, which is not the same as a structural error.
POTWIERDZONE, OBALONE, NIEROZSTRZYGNIETE = "potwierdzone", "obalone", "nierozstrzygnięte"
RESOLVED = (POTWIERDZONE, OBALONE)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def guard_test_part(config: dict[str, Any]) -> None:
    """Refuses to touch the test part before the configuration is frozen.

    This is a rule of the project, not a convenience: a number computed on the
    test part before freezing cannot be un-seen, and every later decision would
    be taken in its light. The flag has to be set deliberately in the config.
    """
    if config.get("czesc") == "testowa" and not config.get("konfiguracja_zamrozona"):
        raise SystemExit(
            "Odmowa: liczenie metryk na czesci testowej przed zamrozeniem konfiguracji.\n"
            "Po spelnieniu warunkow protokolu zapisz konfiguracja_zamrozona: true w commicie\n"
            "przed utworzeniem tagu. Uruchamiaj dopiero po rzeczywistym zamrozeniu i verify_freeze;\n"
            "sama flaga nie dowodzi zamrozenia. Kolejnosc: docs/zamrozenie.md."
        )


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
# Both the interval and the paired test come from `src.evaluation.statystyka`,
# the standalone module of point 29. It is not reimplemented here: the number of
# replications, the seed and the exact two-sided McNemar variant are fixed in
# config/statystyka.yaml so that every metric in the thesis is computed under one
# protocol, and a second implementation could drift from it without anyone
# noticing. That module takes observations keyed by permanent claim identifier
# and resamples whole claims, which is the right unit here: the judgements of one
# claim share a retrieval and are not independent of each other.


def statistics_config(path: Path = STATISTICS_CONFIG) -> statystyka.StatisticsConfig:
    return statystyka.load_config(path)


def interval(observations: dict[str, Any],
             statistic: Callable[[Sequence[Any]], float | None],
             config: statystyka.StatisticsConfig) -> statystyka.BootstrapResult:
    return statystyka.bootstrap(observations, statistic, config=config)


def share(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def fmt(value: float | None) -> str:
    return "     -" if value is None else f"{value:>6.1%}"


def fmt_ci(result: statystyka.BootstrapResult | None) -> str:
    if result is None or result.ci_low is None or result.ci_high is None:
        return "            -"
    return f"[{result.ci_low:.1%}, {result.ci_high:.1%}]"


# --------------------------------------------------------------------------- #
# point 26: Hit@5 and Hit@20
# --------------------------------------------------------------------------- #

def judged_fragments(journal: Path, run_id: str) -> dict[tuple[str, str], bool]:
    """A judgement belongs to (claim, fragment), shared only across its variants.

    Repeated successful judgements may agree, but cannot overwrite a conflicting
    judgement. Errors never supply a negative rating or erase a valid rating.
    """
    out: dict[tuple[str, str], bool] = {}
    for row in read_jsonl(journal):
        if row.get("record_type") == "run" or row.get("id_przebiegu") != run_id or row.get("blad"):
            continue
        claim_id = row["id_twierdzenia"]
        for fragment_id, rating in row["ocena"].items():
            if type(rating.get("rownowazny")) is not bool:
                raise ValueError("Judge equivalence must be a boolean, not a truthy string")
            key = (claim_id, fragment_id)
            value = rating["rownowazny"]
            if key in out and out[key] != value:
                raise ValueError("Conflicting judgements for the same claim/fragment pair")
            out[key] = value
    return out


def hit_table(runs: list[dict[str, Any]], ratings: dict[tuple[str, str], bool],
              variants: dict[str, str],
              cutoffs: dict[str, int]) -> dict[str, dict[str, bool | None]]:
    """Per claim and per variant: did any fragment in the cut count as a hit.

    Denominator: every claim in the part, including claims where the judge found
    no hit anywhere. A claim with an unjudged fragment inside the cut is left as
    None and counted separately, never silently scored as a miss -- an absent
    judgement is missing information, not evidence of absence.
    """
    table: dict[str, dict[str, bool | None]] = {name: {} for name in variants}
    for row in runs:
        claim_id = row["id_twierdzenia"]
        if any(claim_id in column for column in table.values()):
            raise ValueError("Duplicate claim in retrieval evaluation input")
        for name, field in variants.items():
            ids = [f["id_fragmentu"] for f in row[field][:cutoffs[name]]]
            if any((claim_id, i) not in ratings for i in ids):
                table[name][claim_id] = None
                continue
            table[name][claim_id] = any(ratings[(claim_id, i)] for i in ids)
    return table


def scored_only(column: dict[str, bool | None]) -> dict[str, bool]:
    return {claim: value for claim, value in column.items() if value is not None}


def hit_share(sample: Sequence[bool]) -> float | None:
    return share(sum(1 for value in sample if value), len(sample))


def report_hit(config: dict[str, Any]) -> dict[str, Any]:
    from src.evaluation.raporty import run_report

    return run_report(config, "hit")


# --------------------------------------------------------------------------- #
# point 27: verdict metrics
# --------------------------------------------------------------------------- #

def load_reference(path: Path) -> dict[str, str]:
    """Claim identifier -> the mapped Demagog verdict, potwierdzone or obalone."""
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return {r["id_twierdzenia"]: r["verdict_mapped"] for r in csv.DictReader(handle)}


def overall_accuracy(rows: Sequence[dict[str, Any]]) -> float | None:
    """Correct verdicts over EVERY claim in the main part.

    Denominator: all claims handled, with no exclusions whatsoever. Abstentions
    are in it and count as a failure to decide correctly; structural errors are
    in it for the same reason. Section 2.4 fixes this reading, and the docstring
    of `selective_accuracy` states the contrasting one.
    """
    if not rows:
        return None
    return sum(1 for r in rows if r["poprawny"]) / len(rows)


def selective_accuracy(rows: Sequence[dict[str, Any]]) -> float | None:
    """Correct verdicts over the claims the system actually decided.

    Denominator: only claims answered `potwierdzone` or `obalone`. Abstentions
    are OUT of it, and structural errors are out of it as well, because neither
    is a decision the system took. This is why it must always be read next to
    the abstention rate: a system that decides three times and is right three
    times scores 100% here.
    """
    decided = [r for r in rows if r["werdykt"] in RESOLVED]
    if not decided:
        return None
    return sum(1 for r in decided if r["poprawny"]) / len(decided)


def abstention_rate(rows: Sequence[dict[str, Any]]) -> float | None:
    """Abstentions over all claims.

    Denominator: all claims, as in overall accuracy. The numerator counts
    `nierozstrzygnięte` only: a structural error is a failure to produce a
    readable answer, not a decision to abstain, and merging the two would credit
    a broken answer as deliberate caution.
    """
    if not rows:
        return None
    return sum(1 for r in rows if r["werdykt"] == NIEROZSTRZYGNIETE) / len(rows)


def structural_error_rate(rows: Sequence[dict[str, Any]]) -> float | None:
    """Structural errors over all claims. Reported separately, per section 2.4,
    because the rate is itself information about a model's operational maturity."""
    if not rows:
        return None
    return sum(1 for r in rows if r["werdykt"] is None) / len(rows)


def false_confirmation_rate(rows: Sequence[dict[str, Any]]) -> float | None:
    """False claims the system confirmed, over ALL false claims.

    Denominator: every claim whose reference verdict is `obalone`, including
    those where the system abstained or failed. The measure is directional risk,
    so restricting it to decided cases would make a system that abstains on the
    hard false claims look safer than one that answers them.
    """
    false_claims = [r for r in rows if r["odniesienie"] == OBALONE]
    if not false_claims:
        return None
    return sum(1 for r in false_claims if r["werdykt"] == POTWIERDZONE) / len(false_claims)


def false_refutation_rate(rows: Sequence[dict[str, Any]]) -> float | None:
    """True claims the system refuted, over ALL true claims. Denominator as above."""
    true_claims = [r for r in rows if r["odniesienie"] == POTWIERDZONE]
    if not true_claims:
        return None
    return sum(1 for r in true_claims if r["werdykt"] == OBALONE) / len(true_claims)


def balanced_selective_accuracy(rows: Sequence[dict[str, Any]]) -> float | None:
    """Mean of the two class sensitivities, computed among decided cases only.

    Denominator: per class, the decided claims of that class. Undefined when
    either class has no decided claim, and reported as undefined rather than as
    the surviving class's value, which would silently become an unbalanced
    measure under a balanced name.
    """
    parts = []
    for label in RESOLVED:
        decided = [r for r in rows if r["odniesienie"] == label and r["werdykt"] in RESOLVED]
        if not decided:
            return None
        parts.append(sum(1 for r in decided if r["poprawny"]) / len(decided))
    return statistics.mean(parts)


VERDICT_METRICS = {
    "poprawnosc ogolna": overall_accuracy,
    "trafnosc selektywna": selective_accuracy,
    "zbalansowana selektywna": balanced_selective_accuracy,
    "odsetek abstencji": abstention_rate,
    "odsetek bledow strukt.": structural_error_rate,
    "falszywe potwierdzenia": false_confirmation_rate,
    "falszywe obalenia": false_refutation_rate,
}


def normalized_verdict_rows(view: Any, reference: dict[str, str]) -> list[dict[str, Any]]:
    """Only closed model outcomes enter metrics; coverage is reported separately.

    Canonical spellings are checked, never repaired in a raw response or record.
    Unknown successful verdicts are a schema mismatch, not a structural failure
    invented by the metric reader. Both actual producers already classify that
    failure before persisting their response.
    """
    if any(label not in RESOLVED for label in reference.values()):
        raise ValueError("H1 requires an explicitly planned main set of mapped binary references")
    rows = []
    for claim_id, raw in view.records.items():
        if claim_id not in reference or raw["status"] not in {"ok", "structural_error"}:
            continue
        verdict = raw.get("werdykt")
        if raw["status"] == "ok" and verdict not in (*RESOLVED, NIEROZSTRZYGNIETE):
            raise ValueError("Unsupported verdict spelling in a successful journal record; schema is not canonical")
        if raw["status"] == "structural_error" and verdict is not None:
            raise ValueError("Structural-error record unexpectedly contains a parsed verdict")
        rows.append({"id_twierdzenia": claim_id, "status": raw["status"], "werdykt": verdict,
                     "odniesienie": reference[claim_id],
                     "poprawny": raw["status"] == "ok" and verdict == reference[claim_id]})
    return rows


def verdict_rows(journal: Path, run_id: str, reference: dict[str, str], *,
                 schema: str | None = None) -> list[dict[str, Any]]:
    """Read a supported real journal; headers and retries are not observations.

    Call `read_journal(...).coverage(planned_ids)` before final comparisons. A
    list returned here contains closed eligible results only, never a synthetic
    failure for missing/transport/in-progress claims.
    """
    from src.evaluation.dzienniki import read_journal

    return normalized_verdict_rows(read_journal(journal, run_id, schema=schema), reference)


def report_verdicts(config: dict[str, Any]) -> dict[str, Any]:
    from src.evaluation.raporty import run_report

    return run_report(config, "werdykty")


# --------------------------------------------------------------------------- #
# point 28: faithfulness
# --------------------------------------------------------------------------- #

def report_faithfulness(config: dict[str, Any]) -> dict[str, Any]:
    from src.evaluation.raporty import run_report

    return run_report(config, "wiernosc")


REPORTS = {"hit": report_hit, "werdykty": report_verdicts, "wiernosc": report_faithfulness}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--co", choices=sorted(REPORTS), required=True)
    args = parser.parse_args()
    report = REPORTS[args.co](load_config(args.config))
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
