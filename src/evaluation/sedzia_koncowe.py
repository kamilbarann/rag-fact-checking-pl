"""Offline judge validation followed by H2, faithfulness and technical counts.

Only the two explicitly named CSVs supply human ratings. No discovery globs,
model calls, journal repairs or writes to frozen configuration are performed.
The author's 2026-09-14 decision permits one named missing judge rating; it
does not permit imputing a negative rating or silently dropping another unit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.evaluation.dzienniki import read_journal
from src.evaluation.sedzia import faithfulness_units, hit_units, judged_units
from src.evaluation.statystyka import bootstrap_report, load_config, mcnemar
from src.evaluation.wejscia_sedziego import (
    faithfulness_rows, hit_rows, load_reference_records,
)
from src.pipeline.dowody import wybierz

MANUAL_DIR = Path("data/runs/walidacja-reczna-20260913")
HIT_CSV = MANUAL_DIR / "arkusz_hit.odpowiedzi.csv"
FAITH_CSV = MANUAL_DIR / "arkusz_wiernosc.odpowiedzi.csv"
PLAN = Path("config/walidacja_sedziego.yaml")
EVAL_CONFIGS = {
    "testowy": Path("config/ewaluacja_testowa.yaml"),
    "odniesienia": Path("config/ewaluacja_odniesienia.yaml"),
}
APPROVED_MISSING = "B-RAG:dmg-ae26f01beca7"
ASPECTS = ("bez_tresci_nieuzrodlowionych", "cytowania_poprawne")
VARIANTS = ("dense5", "rerank5", "pool20")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def packed(value):
    # This is the serialization used by the existing blind-sheet exporter.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def review_id(row):
    return "review-" + hashlib.sha256(packed([
        row["id_przebiegu_generatora"], row["id_twierdzenia"]
    ]).encode()).hexdigest()


def file_info(path):
    path = Path(path)
    require("AI" not in path.name, f"Forbidden AI-named input: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


class Inputs:
    def __init__(self):
        self.files = {}

    def add(self, path, expected=None):
        path = str(path)
        info = file_info(path)
        if expected is not None:
            require(info["sha256"] == expected, f"Checksum mismatch: {path}")
        if path in self.files:
            require(self.files[path] == info, f"Input changed: {path}")
        self.files[path] = info
        return info

    def verify(self):
        for path, info in self.files.items():
            require(file_info(path) == info, f"Input changed during analysis: {path}")


def jsonl(path):
    require("AI" not in Path(path).name, "AI-named input must be skipped")
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def manual_csv(path, fields):
    require("AI" not in Path(path).name, "AI-named input must be skipped")
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ["id_jednostki", *fields], f"CSV schema mismatch: {path}")
        out = {}
        for row in reader:
            require(set(row) == set(reader.fieldnames), f"Malformed CSV row: {path}")
            key = row["id_jednostki"]
            require(key and key not in out, f"Empty/duplicate manual ID: {path}")
            values = {}
            for field in fields:
                allowed = {"tak": True, "nie": False}
                if field == "cytowania_poprawne_kamil":
                    allowed["nd"] = None
                require(row[field] in allowed, f"Missing/unknown manual label: {key}, {field}")
                values[field] = allowed[row[field]]
            out[key] = values
    return out


def table_counts(bundles):
    return tuple(sum(row[i] for row in bundles) for i in range(4))


def agreement_fraction(bundles, metric):
    # Rows: human no/yes; columns: judge no/yes.
    a, b, c, d = table_counts(bundles)
    n = a + b + c + d
    expected = (a + b) * (a + c) + (c + d) * (b + d)
    if metric == "kappa":
        return n * (a + d) - expected, n * n - expected
    if metric == "observed":
        return a + d, n
    if metric == "human_positive":
        return c + d, n
    if metric == "judge_positive":
        return b + d, n
    raise ValueError(f"Unknown agreement metric: {metric}")


def infer(values, groups, fraction, stats):
    numerator, denominator = fraction(list(values.values()))
    estimate = numerator / denominator if denominator else None

    def statistic(rows):
        num, den = fraction(rows)
        return num / den if den else None

    selected_groups = {cid: groups[cid] for cid in values}
    intervals = (bootstrap_report(values, statistic, groups=selected_groups, config=stats).to_dict()
                 if values else None)
    return {"numerator": numerator, "denominator": denominator, "estimate": estimate,
            "n_claims": len(values), "n_groups": len(set(selected_groups.values())),
            "claim_ids": sorted(values), "intervals": intervals,
            "status": "defined" if estimate is not None else "undefined"}


def rate(values, groups, stats):
    require(all(type(v) in (bool, int) and v in (0, 1) for v in values.values()),
            "Rate requires binary observations")
    return infer(values, groups, lambda rows: (sum(rows), len(rows)), stats)


def agreement(pairs_by_claim, groups, stats):
    vectors, disagreements = {}, []
    for cid, pairs in pairs_by_claim.items():
        counts = [0] * 4
        for unit_id, human, judge in pairs:
            require(type(human) is bool and type(judge) is bool, "Agreement needs two bool ratings")
            counts[2 * int(human) + int(judge)] += 1
            if human != judge:
                disagreements.append({"unit_id": unit_id, "claim_id": cid,
                                      "human": human, "judge": judge})
        require(sum(counts) > 0, "Empty claim bundle")
        vectors[cid] = tuple(counts)
    a, b, c, d = table_counts(vectors.values())
    n = a + b + c + d
    return {
        "n_units": n, "n_claims": len(vectors),
        "n_groups": len({groups[cid] for cid in vectors}),
        "table": [[a, b], [c, d]], "table_order": {"rows": "human: no, yes", "columns": "judge: no, yes"},
        "margins": {"human": {"no": a+b, "yes": c+d, "denominator": n},
                    "judge": {"no": a+c, "yes": b+d, "denominator": n}},
        "expected_agreement": {"numerator": (a+b)*(a+c)+(c+d)*(b+d), "denominator": n*n},
        "metrics": {name: infer(vectors, groups, lambda rows, m=name: agreement_fraction(rows, m), stats)
                    for name in ("kappa", "observed", "human_positive", "judge_positive")},
        "disagreements": disagreements,
        "undefined_kappa_meaning": "No units, or expected agreement equals one; not criterion failure.",
    }


def acceptance_status(value, threshold):
    return "undefined_not_a_failure" if value is None else ("met" if value >= threshold else "not_met")


def hit_indicators(evidence_rows, ratings):
    """OR over fragments, never the fraction of positively rated pairs."""
    out = {name: {} for name in VARIANTS}
    for row in evidence_rows:
        cid = row["id_twierdzenia"]
        pool = [f["id_fragmentu"] for f in row["pula"]]
        require(len(pool) == 20 and len(set(pool)) == 20, f"Invalid pool: {cid}")
        selections = {"dense5": row["wybrane"]["przed_rerankingiem"],
                      "rerank5": row["wybrane"]["po_rerankingu"], "pool20": pool}
        for name, ids in selections.items():
            require(len(ids) == (20 if name == "pool20" else 5), "Invalid selection size")
            require(set(ids) <= set(pool), "Selection outside pool")
            values = [ratings[(cid, fid)] for fid in ids]  # Missing ratings raise, no inner join.
            require(all(type(v) is bool for v in values), "Hit needs complete boolean ratings")
            out[name][cid] = any(values)
    return out


def validate_manual(plan, evidence, hit_ratings, faith_records, groups, stats):
    hit = manual_csv(HIT_CSV, ["rownowazny_kamil"])
    faith = manual_csv(FAITH_CSV, [f"{aspect}_kamil" for aspect in ASPECTS])
    chosen_claims = random.Random(plan["hit"]["seed"]).sample(sorted(groups), plan["hit"]["claims"])
    selected_rows = [r for r in evidence if r["id_twierdzenia"] in chosen_claims]
    expected_pairs = {(r["id_twierdzenia"], f["id_fragmentu"]) for r in selected_rows for f in r["pula"]}
    require(set(hit) == {packed(list(key)) for key in expected_pairs}, "Manual H2 IDs differ from sampled frame")
    require(len(hit) == plan["hit"]["expected_pairs"], "Incomplete manual H2 sample")
    human_hit, pairs = {}, {}
    for cid, fid in sorted(expected_pairs):
        unit = packed([cid, fid])
        human = hit[unit]["rownowazny_kamil"]
        human_hit[(cid, fid)] = human
        pairs.setdefault(cid, []).append((unit, human, hit_ratings[(cid, fid)]))
    pair_agreement = agreement(pairs, groups, stats)
    threshold = plan["acceptance"]["hit"]["historical_kappa_threshold"]
    status = acceptance_status(pair_agreement["metrics"]["kappa"]["estimate"], threshold)
    indicators = {}
    human_indicators = hit_indicators(selected_rows, human_hit)
    judge_indicators = hit_indicators(selected_rows, hit_ratings)
    for name in VARIANTS:
        indicators[name] = agreement({cid: [(cid, value, judge_indicators[name][cid])]
                                     for cid, value in human_indicators[name].items()}, groups, stats)

    # Reconstruct the *actual* existing exporter's frame, without reading other
    # coding files or regenerating/altering any human labels or sampling outputs.
    eligible = [r for r in faith_records if not r.get("blad")]
    by_opaque = {review_id(row): row for row in eligible}
    require(len(by_opaque) == len(eligible), "Ambiguous opaque review ID")
    chosen, frames = set(), {}
    for name, spec in plan["faithfulness"]["configurations"].items():
        frame = sorted([r for r in eligible if r["konfiguracja"] == name],
                       key=lambda r: (r["id_przebiegu_generatora"], r["id_twierdzenia"]))
        sample = random.Random(spec["seed"]).sample(frame, min(spec["responses"], len(frame)))
        chosen.update(review_id(row) for row in sample)
        frames[name] = {"actual_frame": len(frame), "selected": len(sample), "seed": spec["seed"]}
    require(set(faith) == chosen, "Manual faithfulness IDs differ from actual sampled frame")
    faith_report = {}
    for name in plan["faithfulness"]["configurations"]:
        selected = {key: labels for key, labels in faith.items() if by_opaque[key]["konfiguracja"] == name}
        faith_report[name] = {}
        for aspect in ASPECTS:
            pairs, nd = {}, []
            for key, labels in selected.items():
                row = by_opaque[key]
                human, judge = labels[f"{aspect}_kamil"], row["ocena"][aspect]
                if aspect == "cytowania_poprawne":
                    has_citations = bool(row["wejscie"]["cytowania"])
                    require(has_citations == (human is not None) == (judge is not None),
                            f"Citation nd disagrees with actual citations: {key}")
                if human is None:
                    nd.append(key)
                    continue
                cid = row["id_twierdzenia"]
                require(cid not in pairs, "Duplicate response in one configuration")
                pairs[cid] = [(key, human, judge)]
            faith_report[name][aspect] = {**agreement(pairs, groups, stats),
                                         "sampled": len(selected), "nd_ids": sorted(nd),
                                         "role": "exploratory_no_threshold"}
    return {"hit_pairs": pair_agreement, "hit_indicators": indicators,
            "acceptance": {"status": status, "threshold": threshold,
                           "bound_measure": "claim_fragment_pair_kappa",
                           "fallback": plan["acceptance"]["hit"]["fallback"]},
            "faithfulness": faith_report, "faithfulness_frames": frames,
            "sampling_frame_limitation": "Actual B-RAG frame: 57 rated responses, not all 58 generator-eligible responses. "
                "The one format error was excluded by the existing exporter before sampling; no sample was redrawn.",
            "human_hit_indicators": human_indicators, "judge_hit_indicators": judge_indicators}


def full_hit(evidence, ratings, groups, stats):
    indicators = hit_indicators(evidence, ratings)
    require(all(set(values) == set(groups) for values in indicators.values()), "Incomplete H2 claims")
    dense, rerank, pool = (indicators[key] for key in VARIANTS)
    loss = {name: {cid: pool[cid] and not selected[cid] for cid in groups}
            for name, selected in (("dense5", dense), ("rerank5", rerank))}
    for name in loss:
        require(sum(loss[name].values()) == sum(pool.values()) - sum(indicators[name].values()), "Hit loss mismatch")
    delta = {cid: int(rerank[cid]) - int(dense[cid]) for cid in groups}
    return {"metrics": {name: rate(values, groups, stats) for name, values in indicators.items()},
            "observations": indicators,
            "pool_hit_lost": {name: rate(values, groups, stats) for name, values in loss.items()},
            "no_pool_hit": rate({cid: not v for cid, v in pool.items()}, groups, stats),
            "rerank_minus_dense": infer(delta, groups, lambda rows: (sum(rows), len(rows)), stats),
            "mcnemar": mcnemar(rerank, dense, config=stats).to_dict(),
            "mcnemar_orientation": "A=rerank5 hit, B=dense5 hit; rows/columns true,false"}


def full_faithfulness(records, groups, stats):
    missing = [row for row in records if row.get("blad")]
    require([r["id_jednostki"] for r in missing] == [APPROVED_MISSING]
            and missing[0]["blad"] == "format" and missing[0].get("ocena") is None,
            "Missing judge records differ from the author's explicit authorization")
    out = {}
    for name in ("B-RAG", "G-RAG"):
        rows = [r for r in records if r["konfiguracja"] == name]
        rated = [r for r in rows if not r.get("blad")]
        no_citations = [r["id_twierdzenia"] for r in rows if not r["wejscie"]["cytowania"]]
        values = {aspect: {r["id_twierdzenia"]: r["ocena"][aspect] for r in rated
                           if r["ocena"][aspect] is not None} for aspect in ASPECTS}
        out[name] = {"expected_responses": len(rows), "rated_responses": len(rated),
                     "missing": [{"unit_id": r["id_jednostki"], "reason": r["blad"]} for r in rows if r.get("blad")],
                     "missing_share": {"numerator": len(rows)-len(rated), "denominator": len(rows)},
                     "no_citations_ids": sorted(no_citations),
                     "observations": values,
                     "metrics": {aspect: rate(v, groups, stats) for aspect, v in values.items()},
                     "all_expected_judgements_available": len(rows) == len(rated),
                     "role": "exploratory; available judgements, no imputation"}
    return out


def recovery_flags(row):
    checkpoint = row["generation_checkpoint"]
    require(checkpoint is not None and checkpoint["status"] == row["status"], "Invalid final generation checkpoint")
    attempts = checkpoint["attempts"]
    initial_bad = any(a["status"] == "structural_error" and a["repair_round"] == 0 for a in attempts)
    recovered = (row["status"] == "ok" and initial_bad
                 and attempts[-1]["status"] == "ok" and attempts[-1]["repair_round"] == 1)
    if row["status"] == "ok" and initial_bad:
        require(recovered, "Unexpected successful format-repair history")
    return initial_bad, recovered


def cap_changed(row, variant):
    pool = row["kandydaci"]
    capped = wybierz(pool, variant, 5, 2)
    uncapped = wybierz(pool, variant, 5, 5)
    key = "przed_rerankingiem" if variant == "gesty" else "po_rerankingu"
    require([r["id_fragmentu"] for r in capped] == row["wybrane"][key], "Recorded cap selection mismatch")
    return {r["id_fragmentu"] for r in capped} != {r["id_fragmentu"] for r in uncapped}


def technical(resources, stats, inputs):
    out = {"recoveries": {}, "document_cap": {}, "journals": []}
    for resource, data in resources.items():
        groups = {cid: r["grupa"] for cid, r in data["references"].items()}
        out["recoveries"][resource] = {}
        for name, view in data["views"].items():
            flags = {cid: recovery_flags(row) for cid, row in view.records.items()}
            all_values = {cid: recovered for cid, (_, recovered) in flags.items()}
            bad_values = {cid: recovered for cid, (bad, recovered) in flags.items() if bad}
            out["recoveries"][resource][name] = {
                "all_claims": rate(all_values, groups, stats),
                "initial_format_errors": rate(bad_values, groups, stats),
                "recovered_ids": sorted(cid for cid, recovered in all_values.items() if recovered),
                "final_structural_errors": sum(row["status"] == "structural_error" for row in view.records.values()),
            }
            path = data["config"]["konfiguracje"][name]["dziennik"]
            out["journals"].append({"path": path, "resource": resource, "kind": "generator",
                                    "configuration": name, **inputs.files[path]})
        out["document_cap"][resource] = {
            variant: rate({r["id_twierdzenia"]: cap_changed(r, variant) for r in data["evidence"]}, groups, stats)
            for variant in ("gesty", "gesty_reranking")}
    for spec in resources["testowy"]["config"]["zadania"].values():
        path = spec["dziennik"]
        out["journals"].append({"path": path, "resource": "testowy", "kind": "judge", **inputs.files[path]})
    out["totals"] = {"eight_generator_journals_bytes": sum(r["bytes"] for r in out["journals"] if r["kind"] == "generator"),
                     "two_judge_journals_bytes": sum(r["bytes"] for r in out["journals"] if r["kind"] == "judge"),
                     "ten_evaluation_journals_bytes": sum(r["bytes"] for r in out["journals"])}
    # Separate disk inventory only. The H3 schema is never parsed for evaluation.
    h3 = Path("data/runs/h3-bielik-001.jsonl")
    if h3.exists():
        info = inputs.add(h3)
        out["h3_disk_only"] = {"path": str(h3), **info}
        out["totals"]["evaluation_plus_h3_bytes"] = out["totals"]["ten_evaluation_journals_bytes"] + info["bytes"]
    else:
        out["h3_disk_only"] = {"path": str(h3), "status": "absent; no substitution"}
    return out


def load_inputs(inputs):
    inputs.add(PLAN)
    plan = yaml.safe_load(PLAN.read_text())
    require(plan["acceptance"]["status"] == "approved", "Acceptance protocol is not approved")
    manifest_path = Path(plan["freeze_manifest"])
    inputs.add(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    for path, spec in manifest["files"].items():
        if path.startswith(("config/", "prompts/")):
            inputs.add(path, spec["sha256"])
    inputs.add(HIT_CSV)
    inputs.add(FAITH_CSV)
    resources = {}
    for resource, path in EVAL_CONFIGS.items():
        inputs.add(path)
        cfg = yaml.safe_load(path.read_text())
        inputs.add(cfg["twierdzenia"])
        inputs.add(cfg["rekordy"])
        references = load_reference_records(cfg)
        require(len(references) == (77 if resource == "testowy" else 52), "Unexpected population size")
        evidence_paths = {spec["dowody"] for spec in cfg["konfiguracje"].values() if spec["dowody"]}
        require(len(evidence_paths) == 1, "RAG variants do not share one evidence file")
        evidence_path = next(iter(evidence_paths))
        inputs.add(evidence_path)
        evidence = hit_rows(evidence_path, references)
        views = {}
        for name, spec in cfg["konfiguracje"].items():
            inputs.add(spec["dziennik"])
            view = read_journal(spec["dziennik"], spec["id_przebiegu"], schema=spec["schemat"])
            require(view.header["nazwa_konfiguracji"] == name, "Configuration header mismatch")
            require(view.coverage(references)["complete"], f"Incomplete generator run: {spec['id_przebiegu']}")
            require(view.header["claims_sha256"] == inputs.files[cfg["twierdzenia"]]["sha256"], "Claims checksum mismatch")
            views[name] = view
        resources[resource] = {"config": cfg, "references": references, "evidence": evidence,
                               "evidence_path": evidence_path, "views": views}
    main = resources["testowy"]
    config = main["config"]
    stats = load_config(config["statystyka"])
    require((stats.n_resamples, stats.seed) == (10000, 42), "Unexpected bootstrap parameters")
    units = {"hit": hit_units(main["evidence"], config["zadania"]["hit"]["fragmentow_na_wywolanie"]), "wiernosc": []}
    for name in config["zadania"]["wiernosc"]["konfiguracje"]:
        spec = config["konfiguracje"][name]
        rows = faithfulness_rows(spec["dziennik"], spec["id_przebiegu"], spec["dowody"], main["references"], name)
        units["wiernosc"].extend(faithfulness_units(rows, name))
    ratings, judge_rows = {}, {}
    for task, expected in units.items():
        spec = config["zadania"][task]
        inputs.add(spec["dziennik"])
        rows = jsonl(spec["dziennik"])
        require(all(r["id_przebiegu"] == spec["id_przebiegu"] for r in rows), "Unexpected judge run")
        require(len(rows) == (308 if task == "hit" else 135), "Unexpected judge row count")
        coverage = judged_units(spec["dziennik"], spec["id_przebiegu"], expected, task=task,
                                model=config["sedzia"], prompt=spec["prompt"])
        require(not coverage["missing_ids"], "Missing judge rows")
        require(coverage["error_ids"] == ([] if task == "hit" else [APPROVED_MISSING]), "Unapproved judge errors")
        ratings[task], judge_rows[task] = coverage, rows
    hit_ratings = {}
    for row in ratings["hit"]["records"].values():
        for fid, value in row["ocena"].items():
            key = row["id_twierdzenia"], fid
            require(key not in hit_ratings, "Duplicate judged claim-fragment pair")
            hit_ratings[key] = value["rownowazny"]
    require(len(hit_ratings) == 77 * 20, "Incomplete H2 pairs")
    return plan, manifest, resources, stats, hit_ratings, judge_rows["wiernosc"]


def percentage(value):
    return "niewyznaczalna" if value is None else f"{100 * value:.2f}%"


def interval(metric, kind, *, kappa=False):
    if metric["intervals"] is None:
        return "niewyznaczalny (brak jednostek)"
    ci = metric["intervals"][kind]
    if ci["status"] != "ok":
        return f"niewyznaczalny ({ci['status']}; {ci['undefined_resamples']}/{ci['n_resamples']} replik)"
    fmt = (lambda v: f"{v:.4f}") if kappa else percentage
    return f"[{fmt(ci['ci_low'])}; {fmt(ci['ci_high'])}]"


def metric_row(label, metric, *, kappa=False):
    value = ("niewyznaczalna" if metric["estimate"] is None else f"{metric['estimate']:.6f}") if kappa else percentage(metric["estimate"])
    return (f"| {label} | {metric['numerator']}/{metric['denominator']} = {value} | "
            f"{metric['n_claims']}/{metric['n_groups']} | {interval(metric, 'classical', kappa=kappa)} | "
            f"{interval(metric, 'grouped', kappa=kappa)} |")


TABLE = ["| Miara | Licznik/mianownik = wynik | Twierdzenia/grupy URL | CI 95% klasyczny | CI 95% grupowy |",
         "|---|---:|---:|---|---|"]


def markdown(report):
    validation = report["validation"]
    lines = ["# Walidacja sędziego i metryki sędziowskie", "",
             f"Obliczono UTC: {report['created_at_utc']}. Źródła, sumy i ID: `report.json`.", "",
             "Wyłącznie dwie wskazane własne tabele ocen; bez plików AI, nowych ocen, wywołań modeli i zmiany danych. "
             "Metryki H2 policzono po walidacji. Zamrożone konfiguracje i prompty zweryfikowano po SHA-256.", "",
             "Bootstrap: 10 000 replikacji na wariant, ziarno 42, percentyle z interpolacją liniową. "
             "Wariant klasyczny losuje twierdzenia; dla H2 zachowuje wszystkie 20 par danego twierdzenia razem. "
             "Wariant grupowy losuje URL opracowania i bierze wszystkie jego twierdzenia. "
             "Nie traktujemy 600 par jako 600 niezależnych losowań. "
             "Wierność: osobno każda konfiguracja i aspekt, jedna odpowiedź na twierdzenie. "
             "Niewyznaczalnych replik nie odrzucamy; ich wystąpienie oznacza niewyznaczalny CI. "
             "Liczebności i rozmiary plików są spisem danych, nie estymatami wymagającymi bootstrapu.", "",
             "## 1. Walidacja", ""]

    def agreement_section(title, result):
        lines.extend([f"### {title}", "", f"Jednostki: {result['n_units']}; twierdzenia: {result['n_claims']}; "
                      f"grupy URL: {result['n_groups']}.", "", *TABLE])
        labels = {"kappa": "Kappa Cohena (iloraz algebraiczny, nie liczba par)", "observed": "Zgodność obserwowana",
                  "human_positive": "Człowiek: tak", "judge_positive": "Sędzia: tak"}
        for name, metric in result["metrics"].items():
            lines.append(metric_row(labels[name], metric, kappa=name == "kappa"))
        a, b = result["table"][0]
        c, d = result["table"][1]
        lines.extend(["", "| Człowiek / sędzia | nie | tak | Margines człowieka |", "|---|---:|---:|---:|",
                      f"| nie | {a} | {b} | {a+b}/{result['n_units']} |",
                      f"| tak | {c} | {d} | {c+d}/{result['n_units']} |",
                      f"| Margines sędziego | {a+c}/{result['n_units']} | {b+d}/{result['n_units']} | {result['n_units']}/{result['n_units']} |", ""])

    agreement_section("H2: 600 par twierdzenie–fragment", validation["hit_pairs"])
    acc = validation["acceptance"]
    labels = {"met": "spełnione", "not_met": "niespełnione", "undefined_not_a_failure": "niewyznaczalne; nie oznacza niespełnienia"}
    lines.extend([f"Jedyne kryterium progowe: kappa par ≥ {acc['threshold']}; **{labels[acc['status']]}**. "
                  "Niewyznaczalna kappa oznacza pusty mianownik lub oczekiwaną zgodność równą jeden; "
                  "nie jest oceną negatywną jakości sędziego.", "",
                  "Jeżeli próg nie jest spełniony, obowiązuje zatwierdzone zawężenie wniosków, bez dodatkowego kodowania. "
                  "Nieistotny wynik H2 nie stanowi wtedy dowodu braku efektu. Poniżej równolegle pokazano "
                  "Hit człowieka na 30 twierdzeniach. Sam współczynnik zgodności nie dowodzi, że błąd "
                  "sędziego jest symetryczny ani że zawsze osłabia różnicę wariantów.", ""])
    for name, result in validation["hit_indicators"].items():
        agreement_section(f"Wskaźnik {name} na 30 twierdzeniach — opisowo, bez progu", result)
    lines.extend(["W powyższych trzech tabelach „Człowiek: tak” i „Sędzia: tak” oznaczają odpowiednie Hit, "
                  "a zgodność dotyczy obecności co najmniej jednego trafienia na twierdzenie.", ""])
    for name, aspects in validation["faithfulness"].items():
        for aspect, result in aspects.items():
            agreement_section(f"Wierność {name}: {aspect} — eksploracyjnie, bez progu", result)
            lines.extend([f"Wylosowano {result['sampled']}; nd wyłączone: {len(result['nd_ids'])}/{result['sampled']}.", ""])
    frames = validation["faithfulness_frames"]
    lines.extend([f"Rama faktycznego losowania: B-RAG {frames['B-RAG']['actual_frame']}/58 dostępnych ocen, "
                  f"G-RAG {frames['G-RAG']['actual_frame']}/77. "
                  "Istniejący eksporter wyłączył odpowiedź bez oceny przed losowaniem; jest to ograniczenie "
                  "względem zapisanej populacji wszystkich odpowiedzi kwalifikujących się do metryk (58 i 77). "
                  "Zgodność odnosi się do odpowiedzi ocenionych przez sędziego. Próby ani etykiet nie zmieniono.", "",
                  "## 2. Metryki na części głównej", "", *TABLE])
    hit = report["metrics"]["hit"]
    for name, metric in hit["metrics"].items():
        lines.append(metric_row(name, metric))
    for name, metric in hit["pool_hit_lost"].items():
        lines.append(metric_row(f"Hit@20 − {name}: utracone trafienie", metric))
    lines.append(metric_row("Brak trafienia w puli 20", hit["no_pool_hit"]))
    lines.append(metric_row("Hit@5 reranking − dense", hit["rerank_minus_dense"]))
    mc = hit["mcnemar"]
    lines.extend(["", "Hit to udział twierdzeń z ≥1 równoważnym fragmentem. "
                  "Różnica puli i piątki ma mianownik wszystkich 77 twierdzeń, nie tylko twierdzeń z trafieniem w puli.", "",
                  f"**H2, dokładny dwustronny McNemar:** {mc['n_claims']}/77 par twierdzeń; "
                  f"tablica (wiersze reranking tak/nie, kolumny dense tak/nie) {mc['table']}; "
                  f"par niezgodnych {mc['discordant_pairs']}/77; p = {mc['p_value']:.12g}. "
                  "Test dotyczy tych samych ID. P jest prawdopodobieństwem dokładnego testu, nie odsetkiem par.", "", *TABLE])
    for name, data in report["metrics"]["faithfulness"].items():
        for aspect, metric in data["metrics"].items():
            lines.append(metric_row(f"{name}: {aspect}", metric))
    lines.extend(["", "**Brak B-RAG:** `B-RAG:dmg-ae26f01beca7`, błąd `format`, brak oceny 1/58. "
                  "Zgodnie z decyzją autora z 2026-09-14 nie rekonstruowano jej ręcznie ani nie zakodowano jako nie. "
                  "Brak treści nieuźródłowionych: B-RAG na 57 ocenach. "
                  "Poprawność cytowań: B-RAG 48 ocen (9 nd w 57 ocenionych odpowiedziach; brakująca odpowiedź również nie cytuje), "
                  "G-RAG 76 ocen (1 nd w 77). Metryki wierności pozostają eksploracyjne.", "",
                  "## 3. Liczniki techniczne", "", "Powrót formatu: początkowy structural_error w repair_round=0 "
                  "i końcowe ok po naprawie w repair_round=1. Ponowienia transportowe nie są naprawą formatu. "
                  "Jedno twierdzenie liczone raz; historia nie jest nową obserwacją.", "", *TABLE])
    for resource, configs in report["technical"]["recoveries"].items():
        for name, item in configs.items():
            lines.append(metric_row(f"{resource} {name}: powroty / wszystkie", item["all_claims"]))
            lines.append(metric_row(f"{resource} {name}: powroty / początkowe błędy formatu", item["initial_format_errors"]))
    lines.extend(["", "Ograniczenie dwóch fragmentów: porównanie zbioru zapisanej piątki z piątką "
                  "bez limitu na dokument, przy tych samych zapisanych wynikach i stabilnej kolejności remisu. "
                  "Żadnego ponownego wyszukiwania. Osobno oba warianty i oba zasoby.", "", *TABLE])
    for resource, variants in report["technical"]["document_cap"].items():
        for name, metric in variants.items():
            lines.append(metric_row(f"{resource}: {name}", metric))
    lines.extend(["", "### Rozmiary dzienników", "", "Rozmiar nieskompresowanych plików w bajtach, "
                  "wraz z nagłówkami, pełną historią, promptami i odpowiedziami; nie liczba jednostek analizy.", "",
                  "| Plik | Bajty |", "|---|---:|"])
    for row in report["technical"]["journals"]:
        lines.append(f"| `{row['path']}` | {row['bytes']:,} |")
    for name, size in report["technical"]["totals"].items():
        lines.append(f"| {name} | {size:,} |")
    lines.extend(["", "H3 uwzględniono wyłącznie w osobnej sumie zajętości dysku; "
                  "nie odczytywano jego obserwacji ani nie dodawano ich do metryk.", "",
                  "## Kontrole i ograniczenia", "",
                  "600/600 ręcznych ID H2 oraz 30/30 wierności zgodnych z odtworzonym istniejącym losowaniem. "
                  "1540/1540 ocen par na 77 twierdzeniach; 308 paczek po 5 nie jest mianownikiem Hit. "
                  "135/135 wpisów wierności, 134/135 ocen; 1/58 B-RAG pozostaje brakiem. "
                  "Wszystkie osiem planów generatorów kompletne; 4×77 + 4×52 = 516 jednostek. "
                  "Sprawdzono powiązanie dowodów, promptów, lokalnych cytowań, ocen i referencji po trwałych ID "
                  "oraz zapisane sumy sędziego. Żadna metryka nie używa nagłówka jako obserwacji.", "",
                  "W części głównej 77 twierdzeń pochodzi z 77 URL; klasyczny i grupowy bootstrap mają "
                  "tę samą jednostkę empiryczną. Drobne różnice percentyli mogą wynikać z kolejności "
                  "sortowania ID i URL przy tym samym ziarnie. Zależności między różnymi URL nie są tu modelowane.", "",
                  f"Pominięte nazwy zawierające AI: {report['skipped_ai_names'] or 'brak w sprawdzonych dwóch katalogach'}. "
                  "Nie używano globów ani innych arkuszy jako ocen własnych.", "",
                  "Pełne identyfikatory, tablice, marginesy, sumy kontrolne, braki i rozkłady niezgodności "
                  "zapisano w JSON. Raport dotyczy danych właściwego eksperymentu, nie próby pilotażowej.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists; refusing to overwrite results")
    inputs = Inputs()
    plan, manifest, resources, stats, hit_ratings, faith_records = load_inputs(inputs)
    groups = {cid: row["grupa"] for cid, row in resources["testowy"]["references"].items()}
    validation = validate_manual(plan, resources["testowy"]["evidence"], hit_ratings, faith_records, groups, stats)
    print("Manual validation completed; computing full-material metrics.", flush=True)
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(),
              "analysis_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "freeze": {key: manifest[key] for key in ("tag", "commit", "frozen_at_utc")},
              "statistics": asdict(stats), "acceptance_config": plan["acceptance"],
              "validation": validation,
              "metrics": {"hit": full_hit(resources["testowy"]["evidence"], hit_ratings, groups, stats),
                          "faithfulness": full_faithfulness(faith_records, groups, stats)},
              "technical": technical(resources, stats, inputs),
              "skipped_ai_names": [str(Path(directory)/entry.name)
                                   for directory in (Path("data/runs"), MANUAL_DIR)
                                   for entry in os.scandir(directory) if "AI" in entry.name]}
    for path in (Path(__file__).resolve().relative_to(Path.cwd()), Path("src/evaluation/statystyka.py"),
                 Path("src/evaluation/dzienniki.py"), Path("src/evaluation/sedzia.py"),
                 Path("src/evaluation/wejscia_sedziego.py"), Path("src/pipeline/dowody.py")):
        inputs.add(path)
    inputs.verify()
    report["inputs"] = inputs.files
    args.output.mkdir(parents=True)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    (args.output / "report.md").write_text(markdown(report), encoding="utf-8")
    print(f"Saved {args.output / 'report.json'} and report.md", flush=True)


if __name__ == "__main__":
    main()
