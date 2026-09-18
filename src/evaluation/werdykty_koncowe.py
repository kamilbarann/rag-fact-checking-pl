"""Offline verdict-only analysis of complete, frozen generator journals.

    uv run python -m src.evaluation.werdykty_koncowe --output data/reports/werdykty-koncowe

No models, judge ratings, H3 observations, retrieval or data repair. Wikipedia
membership comes from all five shared prompt fragments, independently of outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import yaml

from src.common.dokument import DOMAINS, SOURCES
from src.evaluation import metryki, statystyka
from src.evaluation.dzienniki import read_journal
from src.evaluation.raporty import _validate_configuration
from src.evaluation.wejscia_sedziego import hit_rows, load_reference_records
from src.generation.prompts import PromptTemplate, build_prompt
from src.pipeline.contracts import normalize_query
from src.pipeline.dowody import POLA_PROMPTU

CONFIGURATIONS = ("B-RAG", "B-LLM", "G-RAG", "G-LLM")
CORE_METRICS = ("accuracy_all", "accuracy_without_structural", "selective_accuracy",
                "abstention_rate", "balanced_selective_accuracy")
LABELS = {
    "accuracy_all": "1a. Poprawność ogólna (podstawowa)",
    "accuracy_without_structural": "1b. Poprawność bez błędów strukturalnych",
    "selective_accuracy": "2. Trafność selektywna",
    "abstention_rate": "3. Odsetek abstencji",
    "balanced_selective_accuracy": "4. Zbalansowana trafność selektywna",
    "false_refutation_rate": "5. Fałszywe obalenia (odniesienia)",
    "false_confirmation_rate": "6. Fałszywe potwierdzenia (część główna)",
}
FUNCTIONS = {
    "accuracy_all": metryki.overall_accuracy,
    "selective_accuracy": metryki.selective_accuracy,
    "abstention_rate": metryki.abstention_rate,
    "balanced_selective_accuracy": metryki.balanced_selective_accuracy,
    "false_refutation_rate": metryki.false_refutation_rate,
    "false_confirmation_rate": metryki.false_confirmation_rate,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    require(all(isinstance(row, dict) for row in rows), f"Non-object JSONL record: {path}")
    return rows


class InputFiles:
    """Snapshot hashes, then refuse publication if any input changed meanwhile."""

    def __init__(self):
        self.files = {}

    def add(self, path, expected=None):
        path = Path(path)
        item = {"sha256": sha256(path), "bytes": path.stat().st_size}
        if expected is not None:
            require(item["sha256"] == expected, f"Checksum mismatch: {path}")
        previous = self.files.setdefault(str(path), item)
        require(previous == item, f"Input changed during analysis: {path}")

    def verify_unchanged(self):
        for path in tuple(self.files):
            self.add(path)


def discover_runs(directory, plans):
    """Names come from headers; resource identity comes from the recorded plan."""
    by_plan = {str(Path(path).resolve()): resource for resource, path in plans.items()}
    found, ignored = {}, []
    for path in sorted(Path(directory).glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            first = handle.readline()
        require(bool(first), f"Empty journal cannot be classified: {path}")
        header = json.loads(first)
        require(isinstance(header, dict), f"Invalid first record: {path}")
        if header.get("record_type") != "run":
            ignored.append({"path": str(path), "reason": "not_a_generator_run_header"})
            continue
        if str(header.get("purpose", "")).startswith("h3"):
            ignored.append({"path": str(path), "reason": "h3_schema_excluded"})
            continue
        plan = header.get("config", {}).get("claims_file")
        resource = by_plan.get(str(Path(plan).resolve())) if isinstance(plan, str) else None
        if resource is None:
            ignored.append({"path": str(path), "reason": "outside_requested_plans"})
            continue
        name = header.get("nazwa_konfiguracji")
        require(name in CONFIGURATIONS, f"Unknown configuration in header: {path}: {name}")
        key = (resource, name)
        require(key not in found, f"Multiple journals for {key}: {path}")
        found[key] = path
    expected = set(itertools.product(plans, CONFIGURATIONS))
    require(set(found) == expected, f"Missing generator runs: {sorted(expected - set(found))}")
    return found, ignored


def wikipedia_scope(evidence):
    five, twenty, selections = [], [], {}
    for cid, row in sorted(evidence.items()):
        fragments = {f["id_fragmentu"]: f for f in row["pula"]}
        require(len(fragments) == 20, f"Expected 20 distinct candidates: {cid}")
        ids = row["wybrane"]["po_rerankingu"]
        require(len(ids) == len(set(ids)) == 5 and set(ids) <= fragments.keys(),
                f"Expected five shared prompt fragments: {cid}")
        sources = {fid: fragment["zrodlo"] for fid, fragment in fragments.items()}
        require(set(sources.values()) <= SOURCES, f"Unknown evidence source: {cid}")
        if all(sources[fid] == "wikipedia" for fid in ids):
            five.append(cid)
        if all(source == "wikipedia" for source in sources.values()):
            twenty.append(cid)
        selections[cid] = {"prompt_fragment_ids": ids,
                           "prompt_sources": [sources[fid] for fid in ids],
                           "pool_source_counts": dict(Counter(sources.values()))}
    require(set(twenty) <= set(five), "All-Wikipedia pool must imply all-Wikipedia prompt")
    lost = sorted(set(five) - set(twenty))
    return {"definition": "all_five_shared_reranked_prompt_fragments_have_source_wikipedia",
            "independent_of_verdict_status_and_citations": True,
            "n_claims": len(evidence), "prompt_five_ids": five, "pool_twenty_ids": twenty,
            "primary_in_pool_but_not_prompt_ids": lost, "selections": selections,
            "counts": {"prompt_five": {"numerator": len(five), "denominator": len(evidence)},
                       "pool_twenty": {"numerator": len(twenty), "denominator": len(evidence)},
                       "primary_in_pool_but_not_prompt": {"numerator": len(lost), "denominator": len(evidence)}}}


def validate_prompt(view, evidence):
    """Check actual availability for structural errors as well as successful answers."""
    rag = view.header["config"]["retrieval"]["enabled"]
    template = PromptTemplate(**view.header["prompts"]["rag" if rag else "no_retrieval"])
    require(hashlib.sha256(template.text.encode()).hexdigest() == template.sha256, "Invalid prompt template hash")
    for cid, row in view.records.items():
        available = evidence[cid]
        ids = available["wybrane"]["po_rerankingu"] if rag else []
        pool = {f["id_fragmentu"]: f for f in available["pula"]}
        fragments = [{key: pool[fid][key] for key in POLA_PROMPTU} for fid in ids]
        built = build_prompt(row["twierdzenie"], fragments, retrieval=rag, template=template)
        require(built.text == row["prompt"] and built.citation_map == row["odwzorowanie_numerow"]
                and row["prompt_sha256"] == template.sha256, f"Prompt differs from shared evidence: {cid}")
        if rag:
            expected_pool = [{key: c[key] for key in ("id_fragmentu", "ocena_kosinusowa")}
                             for c in available["kandydaci"]]
            expected_selected = [{key: next(c for c in available["kandydaci"] if c["id_fragmentu"] == fid)[key]
                                  for key in ("id_fragmentu", "ocena_rerankera")} for fid in ids]
            require(row["kandydaci"] == expected_pool and row["wybrane"]["po_rerankingu"] == expected_selected,
                    f"Recorded candidate/selection diagnostics differ: {cid}")
        else:
            require(not row["kandydaci"] and not any(row["wybrane"].values()), f"LLM received evidence: {cid}")


def load_inputs(runs_dir, config_paths, manifest_path, inputs):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    inputs.add(manifest_path)
    checksum_path = Path(manifest_path).with_suffix(".sha256")
    inputs.add(checksum_path)
    require(sha256(manifest_path) == checksum_path.read_text().split()[0], "Freeze manifest hash mismatch")
    for path, spec in manifest["files"].items():
        if path.startswith(("config/", "prompts/")):
            inputs.add(path, spec["sha256"])
    configs = {resource: yaml.safe_load(Path(path).read_text()) for resource, path in config_paths.items()}
    plans = {resource: cfg["twierdzenia"] for resource, cfg in configs.items()}
    found, ignored = discover_runs(runs_dir, plans)
    resources = {}
    for resource, cfg in configs.items():
        require(cfg.get("konfiguracja_zamrozona") is True, f"Unfrozen evaluation configuration: {resource}")
        require(set(cfg["konfiguracje"]) == set(CONFIGURATIONS), "Exactly four configurations required")
        inputs.add(plans[resource])
        inputs.add(cfg["rekordy"])
        records = load_reference_records(cfg)
        raw_plan = jsonl(plans[resource])
        plan = {r["id_twierdzenia"]: r for r in raw_plan}
        require(len(raw_plan) == len(plan) == len(records), "Duplicate or incomplete planned IDs")
        expected_labels = {"obalone": 59, "potwierdzone": 18} if resource == "main" else {"potwierdzone": 52}
        require(dict(Counter(r["verdict_mapped"] for r in records.values())) == expected_labels,
                f"Reference distribution differs from the approved plan: {resource}")
        for cid, row in plan.items():
            require(row["domena"] in DOMAINS, f"Missing/unknown criterion-A domain: {cid}")
            require(row["grupa"] == records[cid]["grupa"] and row["werdykt_mapped"] == records[cid]["verdict_mapped"],
                    f"Plan and Demagog disagree on article URL or reference: {cid}")
        evidence_path = cfg["konfiguracje"]["B-RAG"]["dowody"]
        require(evidence_path == cfg["konfiguracje"]["G-RAG"]["dowody"], "RAG variants require one shared evidence file")
        inputs.add(evidence_path)
        evidence = {r["id_twierdzenia"]: r for r in hit_rows(evidence_path, records)}
        evidence_header = jsonl(evidence_path)[0]
        require(evidence_header["claims_sha256"] == sha256(plans[resource]), "Evidence plan hash mismatch")
        resource_result = {"plan": plan, "evidence_file": evidence_path, "wikipedia": wikipedia_scope(evidence), "runs": {}}
        for name in CONFIGURATIONS:
            path = found[resource, name]
            inputs.add(path)
            header = jsonl(path)[0]
            view = read_journal(path, header["id_przebiegu"], schema="pipeline_v1")
            spec = cfg["konfiguracje"][name]
            _validate_configuration(view, spec, name)
            require(view.header["id_przebiegu"] == spec["id_przebiegu"], "Run ID differs from the approved plan")
            coverage = view.coverage(plan)
            require(coverage["complete"], f"Incomplete {resource}/{name}: {coverage}")
            for source_path, digest in header["source_sha256"].items():
                inputs.add(source_path, digest)
            retrieval = header["config"]["retrieval"]
            if retrieval["enabled"]:
                require(retrieval["wariant"] == "gesty_reranking" and retrieval["dowody"] == evidence_path,
                        "Different prompt evidence variant")
                inputs.add(evidence_path, retrieval["dowody_sha256"])
            for cid, row in view.records.items():
                require(row["uwzglednic_w_metrykach"] is True, f"Closed record excluded from metrics: {cid}")
                require(normalize_query(row["twierdzenie"]) == normalize_query(plan[cid]["tekst_twierdzenia"]),
                        f"Text/ID mismatch: {cid}")
            validate_prompt(view, evidence)
            observations = metryki.normalized_verdict_rows(view, {cid: r["verdict_mapped"] for cid, r in records.items()})
            resource_result["runs"][name] = {
                "journal": str(path), "run_id": header["id_przebiegu"], "coverage": coverage,
                "provenance": {k: header[k] for k in ("started_at", "wersja_kodu", "source_sha256", "claims_sha256", "corpus")},
                "diagnostics": view.diagnostics,
                "observations": {r["id_twierdzenia"]: {**r, "domain": plan[r["id_twierdzenia"]]["domena"],
                                     "article_url": plan[r["id_twierdzenia"]]["grupa"]} for r in observations}}
        resources[resource] = resource_result
        print(f"Validated {resource}: {len(plan)} claims, all four runs and actual prompt fragments", flush=True)
    require(not (resources["main"]["plan"].keys() & resources["reference"]["plan"].keys()), "Resource ID overlap")
    main_urls = {r["grupa"] for r in resources["main"]["plan"].values()}
    require(not main_urls.intersection(r["grupa"] for r in resources["reference"]["plan"].values()), "Resource article URL overlap")
    return resources, ignored, manifest


def denominator_rows(rows, metric):
    if metric == "accuracy_without_structural":
        return [r for r in rows if r["status"] == "ok"]
    if metric in {"selective_accuracy", "balanced_selective_accuracy"}:
        return [r for r in rows if r["werdykt"] in metryki.RESOLVED]
    if metric in {"false_confirmation_rate", "false_refutation_rate"}:
        label = metryki.OBALONE if metric == "false_confirmation_rate" else metryki.POTWIERDZONE
        return [r for r in rows if r["odniesienie"] == label]
    require(metric in CORE_METRICS, f"Unknown metric: {metric}")
    return list(rows)


def statistic(rows, metric):
    if metric == "accuracy_without_structural":
        return metryki.overall_accuracy(denominator_rows(rows, metric))
    return FUNCTIONS[metric](rows)


def point_counts(rows, metric):
    eligible = denominator_rows(rows, metric)
    if metric == "balanced_selective_accuracy":
        components = []
        for label in metryki.RESOLVED:
            values = [r for r in eligible if r["odniesienie"] == label]
            components.append({"reference": label, "numerator": sum(r["poprawny"] for r in values),
                               "denominator": len(values)})
        numerator = (sum(c["numerator"] / c["denominator"] for c in components)
                     if all(c["denominator"] for c in components) else None)
        result = {"numerator": numerator, "denominator": 2, "denominator_unit": "reference_classes",
                  "components": components}
    else:
        if metric == "abstention_rate":
            numerator = sum(r["werdykt"] == metryki.NIEROZSTRZYGNIETE for r in eligible)
        elif metric in {"false_confirmation_rate", "false_refutation_rate"}:
            wrong = metryki.POTWIERDZONE if metric == "false_confirmation_rate" else metryki.OBALONE
            numerator = sum(r["werdykt"] == wrong for r in eligible)
        else:
            numerator = sum(r["poprawny"] for r in eligible)
        result = {"numerator": numerator, "denominator": len(eligible), "denominator_unit": "claims"}
    return {**result, "estimate": statistic(rows, metric), "n_claims_in_denominator": len(eligible),
            "denominator_claim_ids": sorted(r["id_twierdzenia"] for r in eligible),
            "n_groups_in_denominator": len({r["article_url"] for r in eligible})}


def estimate(observations, metric, stats):
    rows = list(observations.values())
    result = point_counts(rows, metric)
    result.update(n_claims=len(rows), n_groups=len({r["article_url"] for r in rows}))
    if observations:
        result["intervals"] = statystyka.bootstrap_report(
            observations, partial(statistic, metric=metric),
            groups={cid: r["article_url"] for cid, r in observations.items()}, config=stats).to_dict()
    else:
        result["intervals"] = {variant: {"status": "empty_population", "estimate": None,
            "ci_low": None, "ci_high": None, "n_claims": 0, "n_groups": 0,
            "n_resamples": 0, "requested_resamples": stats.n_resamples,
            "valid_resamples": 0, "undefined_resamples": 0, "seed": stats.seed,
            "confidence_level": stats.confidence_level} for variant in ("classical", "grouped")}
    return result


def summarize_scope(resource, ids, metrics, stats):
    require(set(ids) <= resource["plan"].keys(), "Analysis subset outside the approved plan")
    return {name: {metric: estimate({cid: run["observations"][cid] for cid in sorted(ids)}, metric, stats)
                   for metric in metrics} for name, run in resource["runs"].items()}


def build_report(resources, stats):
    main, reference = resources["main"], resources["reference"]
    report = {"schema_version": 1, "task": "verdicts_only", "complete": True,
              "statistics": {"n_resamples": stats.n_resamples, "seed": stats.seed,
                             "confidence_level": stats.confidence_level, "method": "percentile",
                             "undefined_policy": "existing statystyka.py: no deletion or replacement of undefined replicates"},
              "resources": {}, "main": {}, "mcnemar": []}
    for label, resource in resources.items():
        plan = resource["plan"]
        groups = Counter(r["grupa"] for r in plan.values())
        wiki = resource["wikipedia"]
        wiki["n_groups_prompt_five"] = len({plan[cid]["grupa"] for cid in wiki["prompt_five_ids"]})
        wiki["n_groups_pool_twenty"] = len({plan[cid]["grupa"] for cid in wiki["pool_twenty_ids"]})
        report["resources"][label] = {"n_claims": len(plan), "n_groups": len(groups),
            "group_size_distribution": dict(Counter(groups.values())),
            "reference_counts": dict(Counter(r["werdykt_mapped"] for r in plan.values())),
            "domain_counts": {d: sum(r["domena"] == d for r in plan.values()) for d in sorted(DOMAINS)},
            "article_url_source": "plan.grupa joined by permanent claim ID and verified against Demagog.url",
            "evidence_file": resource["evidence_file"], "wikipedia": wiki, "runs": resource["runs"]}
    report["main"]["overall"] = summarize_scope(main, main["plan"], (*CORE_METRICS, "false_confirmation_rate"), stats)
    print("Computed overall main metrics", flush=True)
    report["main"]["domains"] = {}
    for domain in sorted(DOMAINS):
        ids = [cid for cid, row in main["plan"].items() if row["domena"] == domain]
        report["main"]["domains"][domain] = summarize_scope(main, ids, CORE_METRICS, stats)
        print(f"Computed domain {domain}: {len(ids)} claims", flush=True)
    report["main"]["wikipedia_prompt_five"] = summarize_scope(main, main["wikipedia"]["prompt_five_ids"], CORE_METRICS, stats)
    report["reference"] = summarize_scope(reference, reference["plan"], ("false_refutation_rate",), stats)
    for a, b in itertools.combinations(CONFIGURATIONS, 2):
        left, right = (main["runs"][name]["observations"] for name in (a, b))
        test = statystyka.mcnemar({cid: r["poprawny"] for cid, r in left.items()},
                                 {cid: r["poprawny"] for cid, r in right.items()}, config=stats).to_dict()
        table = test["table"]
        report["mcnemar"].append({"a": a, "b": b, "metric": "accuracy_all",
            "role": "confirmatory" if (a, b) == ("B-RAG", "B-LLM") else "exploratory",
            "n_groups": len({r["article_url"] for r in left.values()}),
            "a_correct": {"numerator": sum(table[0]), "denominator": len(left)},
            "b_correct": {"numerator": table[0][0] + table[1][0], "denominator": len(right)},
            "difference": {"numerator": table[0][1] - table[1][0], "denominator": len(left)},
            "difference_intervals": statystyka.bootstrap_report(
                left, metryki.overall_accuracy, b=right,
                groups={cid: r["article_url"] for cid, r in left.items()}, config=stats).to_dict(),
            **test})
    return report


def fraction(item):
    if "components" in item:
        return "(" + " + ".join(f"{c['numerator']}/{c['denominator']}" for c in item["components"]) + ") / 2"
    return f"{item['numerator']}/{item['denominator']}"


def percent(value):
    return "nieokreślona" if value is None else f"{100 * value:.2f}%"


def ci(result):
    if result["status"] == "ok":
        return f"[{percent(result['ci_low'])}; {percent(result['ci_high'])}]"
    return f"— ({result['status']}; nieokr. {result['undefined_resamples']}/{result['n_resamples']})"


def markdown(report):
    lines = ["# Metryki werdyktowe właściwego eksperymentu", "",
        f"Obliczono UTC: {report['created_at_utc']}. Jednostką jest twierdzenie, nagłówki i historia prób nie są obserwacjami.", "",
        "Nie analizowano sędziego ani H3. Wyniki dotyczą kompletnych planów czterech konfiguracji.", "",
        "Poprawność 1a i abstencje mają mianownik całego podzbioru; błąd strukturalny nie jest abstencją. "
        "Wariant 1b usuwa wyłącznie błędy strukturalne. Trafność selektywna obejmuje tylko rozstrzygnięcia. "
        "Zbalansowana trafność to (czułość prawdy + czułość fałszu)/2; podano oba ułamki. "
        "Fałszywe potwierdzenia dzielone są przez wszystkie 59 fałszywych, fałszywe obalenia przez 52 prawdziwe odniesienia.", "",
        "Bootstrap: 10 000 replik, ziarno 42, CI 95%, percentyle z interpolacją liniową. "
        "Losowanie obejmuje cały podzbiór twierdzeń, a mianownik metryki jest wyznaczany ponownie w każdej replice. "
        "Wariant grupowy losuje URL opracowań ze wszystkimi ich twierdzeniami. "
        "N/G oznacza liczbę twierdzeń/grup ramy bootstrapu; n/g oznacza twierdzenia/grupy w mianowniku estymaty. "
        "Nieokreślonych replik nie usunięto: choć jedna oznacza brak obu granic CI. "
        "Pusta domena ma 0 wykonanych replik i nieokreślone metryki, a nie wynik zero.", "",
        "## Kompletność i mianowniki", "",
        "| Zasób | Konfiguracja | Zamknięte/plan | OK/plan | Strukturalne/plan | Opracowania |",
        "|---|---|---:|---:|---:|---:|"]
    for resource, data in report["resources"].items():
        for name, run in data["runs"].items():
            counts = Counter(r["status"] for r in run["observations"].values())
            n = data["n_claims"]
            lines.append(f"| {resource} | {name} | {len(run['observations'])}/{n} | {counts['ok']}/{n} | {counts['structural_error']}/{n} | {data['n_groups']} |")
    lines += ["", "W obu zasobach URL opracowań są unikatowe: każda grupa ma jedno twierdzenie. "
              "Bootstrap grupowy nie wnosi tutaj zależności wewnątrz grup; drobne różnice granic "
              "mogą wynikać ze skończonej liczby replik i innego uporządkowania jednostek.", "",
              "## Pokrycie wyłącznie Wikipedią", "",
              "Podzbiór wyznaczono raz ze wspólnych dowodów, niezależnie od cytowań, werdyktu i statusu. "
              "Ten sam filtr ID obejmuje wszystkie cztery konfiguracje, także bez retrievalu. "
              "Wariant 20 kandydatów jest osobnym licznikiem, nie filtrem metryk.", "",
              "| Zasób | Wszystkie 5 w promptcie: n/N | Wszystkie 20 w puli: n/N | Źródło pierwotne w puli, brak w piątce: n/N | Grupy piątka/pula |",
              "|---|---:|---:|---:|---:|"]
    for resource, data in report["resources"].items():
        wiki = data["wikipedia"]
        values = [fraction(wiki["counts"][key]) for key in ("prompt_five", "pool_twenty", "primary_in_pool_but_not_prompt")]
        lines.append(f"| {resource} | " + " | ".join(values) + f" | {wiki['n_groups_prompt_five']}/{wiki['n_groups_pool_twenty']} |")

    def table(title, values):
        lines.extend(["", f"## {title}", "",
            "| Konfiguracja | Metryka | Licznik/mianownik | Estymata | N/G bootstrap | n/g mianownika | CI klasyczny | CI grupowy |",
            "|---|---|---|---:|---:|---:|---|---|"])
        for name, metrics in values.items():
            for key, value in metrics.items():
                lines.append(f"| {name} | {LABELS[key]} | {fraction(value)} | {percent(value['estimate'])} | "
                    f"{value['n_claims']}/{value['n_groups']} | {value['n_claims_in_denominator']}/{value['n_groups_in_denominator']} | "
                    f"{ci(value['intervals']['classical'])} | {ci(value['intervals']['grouped'])} |")
    table("Część główna — całość", report["main"]["overall"])
    for domain, values in report["main"]["domains"].items():
        table("Część główna — domena " + domain, values)
    table("Część główna — wyłącznie Wikipedia w pięciu fragmentach", report["main"]["wikipedia_prompt_five"])
    table("Grupa odniesienia — fałszywe obalenia", report["reference"])
    lines.extend(["", "## H1 — dokładny dwustronny test McNemara", "",
        "Tablica: [[obie poprawne, tylko A poprawne], [tylko B poprawne, obie niepoprawne]]. "
        "Abstencje i błędy strukturalne oznaczają niepoprawność (wariant 1a). "
        "Przy b+c niezgodnych parach: p=min(1, 2·Σᵢ₌₀^min(b,c) C(b+c,i)/2^(b+c)). "
        "Główne porównanie to B-RAG–B-LLM; pozostałe są eksploracyjne, bez korekty wielokrotności.", "",
        "| A | B | Poprawne A | Poprawne B | Tablica | N/grupy | Niezgodne pary | p dokładne | Rola |",
        "|---|---|---:|---:|---|---:|---:|---:|---|"])
    for test in report["mcnemar"]:
        lines.append(f"| {test['a']} | {test['b']} | {fraction(test['a_correct'])} | {fraction(test['b_correct'])} | "
            f"{test['table']} | {test['n_claims']}/{test['n_groups']} | {test['discordant_pairs']}/{test['n_claims']} | "
            f"{test['p_value']:.10g} | {test['role']} |")
    lines += ["", "Sparowane przedziały różnicy poprawności A − B (punkty procentowe; ta sama rama ID):", "",
              "| A − B | Różnica: licznik/N | Estymata | CI klasyczny | CI grupowy |",
              "|---|---:|---:|---|---|"]
    for test in report["mcnemar"]:
        lines.append(f"| {test['a']} − {test['b']} | {fraction(test['difference'])} | "
            f"{percent(test['accuracy_difference'])} | {ci(test['difference_intervals']['classical'])} | "
            f"{ci(test['difference_intervals']['grouped'])} |")
    lines += ["", "## Pochodzenie i odtworzenie", "",
        "JSON zawiera ID każdej obserwacji i mianownika, URL grup, źródła każdego fragmentu piątki, "
        "diagnostykę historii prób, wyniki wszystkich replik w postaci liczników określonych/nieokreślonych "
        "oraz SHA-256 wejść i kodu analizy. Pełne rozkłady replik nie są zapisywane.", "",
        f"Commit analizy: `{report['analysis_commit']}`; tag źródłowego zamrożenia: `{report['freeze']['tag']}`.", "",
        "Nowy skrypt analizy powstał po generowaniu; jego skrót zapisano osobno, bez zmiany zamrożonych konfiguracji.", "",
        "```sh", report["command"], "```", "", "| Plik wejściowy | Bajtów | SHA-256 |", "|---|---:|---|"]
    for path, item in sorted(report["input_files"].items()):
        lines.append(f"| `{path}` | {item['bytes']} | `{item['sha256']}` |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--output", type=Path, required=True, help="New report directory; existing directories are never overwritten")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), f"Output already exists; choose a new directory: {args.output}")
    inputs = InputFiles()
    statistics_path = Path("config/statystyka.yaml")
    inputs.add(statistics_path)
    stats = statystyka.load_config(statistics_path)
    require((stats.n_resamples, stats.seed, stats.confidence_level, stats.alpha) == (10000, 42, .95, .05),
            "Statistics differ from the requested/frozen protocol")
    config_paths = {"main": Path("config/ewaluacja_testowa.yaml"), "reference": Path("config/ewaluacja_odniesienia.yaml")}
    manifest_path = Path("data/runs/freezes/konfiguracja-testowa-v2/manifest.json")
    resources, ignored, manifest = load_inputs(args.runs_dir, config_paths, manifest_path, inputs)
    for path in (Path(__file__), Path(statystyka.__file__), Path(metryki.__file__)):
        inputs.add(path)
    if args.check_only:
        inputs.verify_unchanged()
        print("All inputs validated; no metrics calculated or files written")
        return
    report = build_report(resources, stats)
    inputs.verify_unchanged()
    import shlex
    report.update(created_at_utc=datetime.now(timezone.utc).isoformat(),
        analysis_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        freeze={key: manifest[key] for key in ("tag", "commit", "frozen_at_utc")},
        input_files=inputs.files, ignored_journals=ignored,
        command=f"uv run python -m src.evaluation.werdykty_koncowe --runs-dir {shlex.quote(str(args.runs_dir))} --output {shlex.quote(str(args.output))}")
    raw_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    raw_markdown = markdown(report)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(raw_json, encoding="utf-8")
    (args.output / "report.md").write_text(raw_markdown, encoding="utf-8")
    print(f"Reports: {args.output}/report.json and report.md", flush=True)


if __name__ == "__main__":
    main()
