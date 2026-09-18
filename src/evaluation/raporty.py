"""Coverage-aware offline reports using the existing paired statistics module.

No intersection repairs incomplete experiments. Partial runs expose missing
observations and point diagnostics, but no confidence intervals or comparisons.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import collections
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation import metryki as metrics, statystyka
from src.evaluation.dzienniki import read_journal


def _groups(groups: dict[str, str], ids) -> dict[str, str]:
    if set(groups) != set(ids):
        raise ValueError("Demagog independence groups must cover exactly the planned claim IDs")
    from urllib.parse import urlsplit
    if any(not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"}
           or not urlsplit(url).hostname for url in groups.values()):
        raise ValueError("Independence groups must be Demagog article URLs")
    return groups


def _estimate(observations, statistic, groups, stats, complete=True):
    point = statistic(list(observations.values())) if observations else None
    intervals = None
    if complete and observations:
        intervals = statystyka.bootstrap_report(
            observations, statistic, groups={cid: groups[cid] for cid in observations}, config=stats).to_dict()
    return {"estimate": point, "n_claims": len(observations),
            "n_groups": len({groups[cid] for cid in observations}), "intervals": intervals,
            "status": "complete" if complete else "incomplete_diagnostic_only"}


def _missing_coverage(ids):
    return {"planned_count": len(ids), "actual_count": 0, "closed_count": 0,
            "status_ids": {key: [] for key in ("ok", "structural_error", "transport_error", "incomplete")},
            "missing_ids": sorted(ids), "unexpected_ids": [], "unclosed_ids": [],
            "damaged_tail": None, "complete": False, "missing_journal": True}


def build_verdict_report(views, reference, groups, stats, main_pair=("B-RAG", "B-LLM")):
    if not reference or any(label not in metrics.RESOLVED for label in reference.values()):
        raise ValueError("H1 needs a nonempty planned set with binary reference verdicts")
    _groups(groups, reference)
    result = {"task": "werdykty", "planned_count": len(reference), "complete": True,
              "configurations": {}, "comparisons": []}
    observations = {}
    for name, view in views.items():
        coverage = view.coverage(reference) if view else _missing_coverage(reference)
        values = metrics.normalized_verdict_rows(view, reference) if view else []
        observations[name] = {row["id_twierdzenia"]: row for row in values}
        result["configurations"][name] = {"coverage": coverage,
            "observations": observations[name],
            "run_header": view.header if view else None,
            "journal_diagnostics": view.diagnostics if view else None,
            "metrics": {metric: _estimate(observations[name], function, groups, stats, coverage["complete"])
                        for metric, function in metrics.VERDICT_METRICS.items()}}
        result["complete"] &= coverage["complete"]
    if not views:
        result["complete"] = False
    if result["complete"]:
        for a, b in itertools.combinations(views, 2):
            # Each configuration must cover the plan, even if both omitted the
            # same claim. Pairwise equality alone does not prove completeness.
            if set(observations[a]) != set(reference) or set(observations[b]) != set(reference):
                raise ValueError("Completed verdict observations do not cover the planned set")
            comparison = {"a": a, "b": b, "contrast": "A - B",
                          "role": "confirmatory" if (a, b) == tuple(main_pair) else "exploratory",
                          "metrics": {}}
            for metric, function in metrics.VERDICT_METRICS.items():
                comparison["metrics"][metric] = statystyka.bootstrap_report(
                    observations[a], function, b=observations[b], groups=groups, config=stats).to_dict()
            comparison["mcnemar"] = statystyka.mcnemar(
                {cid: row["poprawny"] for cid, row in observations[a].items()},
                {cid: row["poprawny"] for cid, row in observations[b].items()}, config=stats).to_dict()
            result["comparisons"].append(comparison)
    else:
        result["comparison_blocker"] = "The entire planned claim set is not closed in every configuration"
    majority = collections.Counter(reference.values()).most_common(1)[0][0]
    baseline = {cid: {"id_twierdzenia": cid, "werdykt": majority, "odniesienie": label,
                      "poprawny": majority == label} for cid, label in reference.items()}
    result["majority_baseline"] = {"label": majority, "observations": baseline,
        "metrics": {name: _estimate(baseline, function, groups, stats, result["complete"])
                    for name, function in metrics.VERDICT_METRICS.items()}}
    return result


def build_hit_report(runs, ratings, groups, stats, planned_ids):
    planned = list(planned_ids)
    if not planned or len(planned) != len(set(planned)):
        raise ValueError("H2 needs a nonempty unique planned claim set")
    _groups(groups, planned)
    normalized = []
    for row in runs:
        if "wybrane" in row:
            row = {**row, "piatka_gesta": [{"id_fragmentu": fid} for fid in row["wybrane"]["przed_rerankingiem"]],
                   "piatka_reranking": [{"id_fragmentu": fid} for fid in row["wybrane"]["po_rerankingu"]]}
        normalized.append(row)
    actual = {row["id_twierdzenia"] for row in normalized}
    variants = {"Hit@5 gesty": "piatka_gesta", "Hit@5 reranking": "piatka_reranking", "Hit@20 pula": "pula"}
    table = metrics.hit_table(normalized, ratings, variants,
                              {"Hit@5 gesty": 5, "Hit@5 reranking": 5, "Hit@20 pula": 20})
    for column in table.values():
        for cid in planned:
            column.setdefault(cid, None)
    missing = {name: sorted(cid for cid in planned if column[cid] is None) for name, column in table.items()}
    complete = actual == set(planned) and all(not ids for ids in missing.values())
    result = {"task": "hit", "planned_count": len(planned), "complete": complete,
              "observations": table,
              "missing_evidence_ids": sorted(set(planned) - actual), "unexpected_ids": sorted(actual-set(planned)),
              "missing_judgement_ids": missing, "variants": {}, "comparison": None}
    for name, column in table.items():
        values = {cid: column[cid] for cid in planned if column[cid] is not None}
        result["variants"][name] = _estimate(values, metrics.hit_share, groups, stats, complete)
    if complete:
        a, b = table["Hit@5 reranking"], table["Hit@5 gesty"]
        result["comparison"] = {"a": "Hit@5 reranking", "b": "Hit@5 gesty", "contrast": "A - B",
            "intervals": statystyka.bootstrap_report(a, metrics.hit_share, b=b, groups=groups, config=stats).to_dict(),
            "mcnemar": statystyka.mcnemar(a, b, config=stats).to_dict()}
        pool = table["Hit@20 pula"]
        result["failure_decomposition"] = {"no_hit_in_pool": sum(not value for value in pool.values()),
            "hit_in_pool_lost_by_reranking_selection": sum(pool[cid] and not a[cid] for cid in planned)}
    else:
        result["comparison_blocker"] = "H2 requires evidence and all judgements for every planned claim"
    return result


def build_faithfulness_report(assessments, units_by_config, coverages, groups, stats):
    """Report the two existing denominators, without inventing absent answers.

    A paired comparison is produced only if both applicable sets agree. When
    structural errors or empty citations make them differ, this is reported and
    never repaired by taking their intersection.
    """
    result = {"task": "wiernosc", "planned_count": len(groups), "complete": True,
              "configurations": {}, "comparisons": []}
    by_aspect = {}
    for name, units in units_by_config.items():
        coverage = coverages[name]
        expected = {unit["id_twierdzenia"]: unit for unit in units}
        ratings = assessments.get(name, {})
        unexpected = sorted(ratings.keys() - expected.keys())
        if unexpected:
            raise ValueError("Unexpected faithfulness judgements for a generator")
        missing = sorted(expected.keys() - ratings.keys())
        complete = coverage["complete"] and not missing
        result["complete"] &= complete
        by_aspect[name] = {"bez_tresci_nieuzrodlowionych": {}, "cytowania_poprawne": {}}
        for cid, rating in ratings.items():
            grounded, cited = rating.get("bez_tresci_nieuzrodlowionych"), rating.get("cytowania_poprawne")
            if type(grounded) is not bool or (cited is not None and type(cited) is not bool):
                raise ValueError("Invalid faithfulness rating")
            has_citations = bool(expected[cid]["cytowania"])
            if has_citations != (cited is not None):
                raise ValueError("Judge citation applicability disagrees with actual generator citations")
            by_aspect[name]["bez_tresci_nieuzrodlowionych"][cid] = grounded
            if has_citations:
                by_aspect[name]["cytowania_poprawne"][cid] = cited
        result["configurations"][name] = {"coverage": coverage, "missing_judgement_ids": missing,
            "observations": by_aspect[name],
            "structural_errors_without_justification": coverage["status_ids"]["structural_error"],
            "no_citations_ids": sorted(cid for cid, unit in expected.items() if not unit["cytowania"]),
            "metrics": {aspect: _estimate(values, metrics.hit_share, groups, stats, complete)
                        for aspect, values in by_aspect[name].items()}}
    if not units_by_config:
        result["complete"] = False
    if result["complete"]:
        for a, b in itertools.combinations(units_by_config, 2):
            for aspect in by_aspect[a]:
                x, y = by_aspect[a][aspect], by_aspect[b][aspect]
                comparison = {"a": a, "b": b, "aspect": aspect, "role": "exploratory", "contrast": "A - B"}
                if not x or set(x) != set(y):
                    comparison.update(status="not_paired_different_or_empty_applicable_sets", intervals=None,
                                      only_a=sorted(x.keys()-y.keys()), only_b=sorted(y.keys()-x.keys()))
                else:
                    comparison.update(status="complete", intervals=statystyka.bootstrap_report(
                        x, metrics.hit_share, b=y, groups={cid: groups[cid] for cid in x}, config=stats).to_dict())
                result["comparisons"].append(comparison)
    return result


def _validate_configuration(view, spec, name):
    if not spec.get("config"):
        return
    from src.generation.config import load_config as load_generation
    from src.pipeline.config import load_config as load_pipeline
    expected = load_pipeline(spec["config"])
    if view.schema != "pipeline_v1" or view.header["config"] != expected:
        raise ValueError("Journal differs from the selected pipeline configuration")
    if expected["configuration_name"] != name:
        raise ValueError("Evaluation configuration name disagrees with the producer")
    generation = load_generation(expected["generation_config"])
    generation.update(run_id=expected["run_id"], journal=expected["journal"],
                      retrieval=expected["retrieval"]["enabled"])
    if view.header["generation_config"] != generation:
        raise ValueError("Generation model or settings differ from the evaluation specification")
    for key, path in generation["prompts"].items():
        template = view.header["prompts"][key]
        if template["path"] != path or template["sha256"] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError("Prompt version differs from the recorded generation run")
    claims_path = Path(expected["claims_file"])
    if view.header.get("claims_sha256") != hashlib.sha256(claims_path.read_bytes()).hexdigest():
        raise ValueError("Planned claim file differs from the producer input")


def _load_views(config, references):
    from src.pipeline.contracts import normalize_query

    result = {}
    for name, spec in config["konfiguracje"].items():
        try:
            view = read_journal(spec["dziennik"], spec["id_przebiegu"], schema=spec.get("schemat"))
        except FileNotFoundError:
            view = None
        if view:
            _validate_configuration(view, spec, name)
            if spec.get("config") and Path(view.header["config"]["claims_file"]).resolve() != Path(config["twierdzenia"]).resolve():
                raise ValueError("Evaluation and producer planned claim files differ")
            for cid, row in view.records.items():
                if cid in references and normalize_query(row["twierdzenie"]) != normalize_query(references[cid]["tekst_twierdzenia"]):
                    raise ValueError(f"Journal text differs from the planned claim: {cid}")
        result[name] = view
    return result


def _judge_ratings(config, task, units):
    from src.evaluation.sedzia import judged_units
    spec = config["zadania"][task]
    return judged_units(spec["dziennik"], spec["id_przebiegu"], units, task=task,
                        model=config["sedzia"], prompt=spec["prompt"])


def _write_report(report, prefix):
    path = Path(prefix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    lines = [f"# Ewaluacja: {report['task']}", "", f"Kompletny przebieg: {report['complete']}.",
             f"Planowane twierdzenia: {report.get('planned_count', 'brak planu')}.", "",
             f"Przedziały klasyczne i grupowe: {report['statistics']['confidence_level']:.0%}, "
             f"{report['statistics']['n_resamples']} replik, ziarno {report['statistics']['seed']}.",
             "Niekompletny przebieg: wyłącznie diagnostyka; bez przedziałów i porównań końcowych.", ""]
    lines += [f"Część: {report.get('part', 'nieustalona')}.", ""]
    if str(report.get("part", "")).startswith("pilotaz"):
        lines += ["**Próba techniczna na starym pilotażu. Nie jest wynikiem końcowego eksperymentu ani oszacowaniem skuteczności badawczej.**", ""]
    for name, item in report.get("configurations", {}).items():
        lines += [f"## {name}", "", "Pokrycie i braki:", "", "```json",
                  json.dumps(item.get("coverage", {}), ensure_ascii=False, indent=2), "```", ""]
        for reason in ("missing_judgement_ids", "no_citations_ids", "structural_errors_without_justification"):
            if item.get(reason):
                lines += [f"{reason}: {item[reason]}", ""]
        for metric, value in item.get("metrics", {}).items():
            lines.extend(_metric_markdown(metric, value))
    for name, item in report.get("variants", {}).items():
        lines.extend(_metric_markdown(name, item))
    if "majority_baseline" in report:
        lines += ["## Baseline większościowy", ""]
        for name, item in report["majority_baseline"]["metrics"].items():
            lines.extend(_metric_markdown(name, item))
    for comparison in report.get("comparisons", []) + ([report["comparison"]] if report.get("comparison") else []):
        lines += [f"## {comparison['a']} − {comparison['b']}", "",
                  f"Charakter porównania: {comparison.get('role', 'H2')}; "
                  f"status: {comparison.get('status', 'complete')}.", ""]
        intervals = comparison.get("metrics", {})
        if comparison.get("intervals"):
            intervals = {comparison.get("aspect", "różnica Hit@5"): comparison["intervals"]}
        for name, pair in intervals.items():
            classical = pair["classical"]
            lines.extend(_metric_markdown(name, {"intervals": pair, "estimate": classical["estimate"],
                "n_claims": classical["n_claims"], "status": classical["status"]}))
        if comparison.get("mcnemar"):
            test = comparison["mcnemar"]
            lines += [f"McNemar: tablica {test['table']}, p = {test['p_value']}; n = {test['n_claims']}.", ""]
        for key in ("only_a", "only_b"):
            if comparison.get(key):
                lines += [f"{key}: {comparison[key]}", ""]
    for name in ("blockers", "missing_evidence_ids", "unexpected_ids", "missing_judgement_ids",
                 "comparison_blocker", "failure_decomposition"):
        if report.get(name):
            lines += [f"{name}: {json.dumps(report[name], ensure_ascii=False)}", ""]
    path.with_suffix(".md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def _provenance(config):
    """Pin inputs and implementation, including local edits, without a Git mutation."""
    paths = {config["twierdzenia"], config["rekordy"], config.get("statystyka", "config/statystyka.yaml")}
    for spec in config.get("konfiguracje", {}).values():
        paths.update(str(spec[key]) for key in ("config", "dziennik", "dowody") if spec.get(key))
    for spec in config.get("zadania", {}).values():
        paths.update(str(spec[key]) for key in ("prompt", "dziennik", "wejscie") if spec.get(key))
    def checksums(items):
        return {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file()
                else None for path in sorted(items)}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {"created_at": datetime.now(timezone.utc).isoformat(), "config": config,
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "inputs_sha256": checksums(paths),
            "source_sha256": checksums(Path(__file__).parent.glob("*.py"))}


def _metric_markdown(name, result):
    intervals = result["intervals"]
    def cell(kind):
        if not intervals:
            return "nie wyznaczono"
        item = intervals[kind]
        return f"[{item['ci_low']:.4f}, {item['ci_high']:.4f}]" if item["ci_low"] is not None else item["status"]
    return [f"| {name} | Estymata | n | Klasyczny CI | Grupowy CI |",
            "|---|---:|---:|---|---|",
            f"| {result['status']} | {result['estimate']} | {result['n_claims']} | {cell('classical')} | {cell('grouped')} |", ""]


def run_report(config: dict[str, Any], task: str) -> dict[str, Any]:
    metrics.guard_test_part(config)
    from src.evaluation.sedzia import faithfulness_units, hit_units
    from src.evaluation.wejscia_sedziego import faithfulness_rows, hit_rows, load_reference_records
    stats = statystyka.load_config(config.get("statystyka", "config/statystyka.yaml"))
    references = {}
    try:
        references = load_reference_records(config)
        groups = {cid: row["grupa"] for cid, row in references.items()}
        if task == "werdykty":
            report = build_verdict_report(_load_views(config, references), {cid: r["verdict_mapped"] for cid, r in references.items()},
                                          groups, stats, config["porownanie_glowne"])
        elif task == "hit":
            spec = config["zadania"]["hit"]
            runs = hit_rows(spec["wejscie"], references)
            units = hit_units(runs, int(spec["fragmentow_na_wywolanie"]))
            judged = _judge_ratings(config, "hit", units)
            ratings = {}
            for row in judged["records"].values():
                for fid, rating in row["ocena"].items():
                    pair = (row["id_twierdzenia"], fid)
                    if pair in ratings or type(rating["rownowazny"]) is not bool:
                        raise ValueError("Ambiguous or invalid claim/fragment judgement")
                    ratings[pair] = rating["rownowazny"]
            report = build_hit_report(runs, ratings, groups, stats, list(references))
            report["judge_coverage"] = {k: v for k, v in judged.items() if k != "records"}
        elif task == "wiernosc":
            views = _load_views(config, references)
            units_by_config, coverage = {}, {}
            for name in config["zadania"][task]["konfiguracje"]:
                view = views[name]
                coverage[name] = view.coverage(references) if view else _missing_coverage(references)
                spec = config["konfiguracje"][name]
                rows = faithfulness_rows(spec["dziennik"], spec["id_przebiegu"], spec["dowody"],
                                         references, name, require_complete=False) if view else []
                units_by_config[name] = faithfulness_units(rows, name)
            units = [unit for values in units_by_config.values() for unit in values]
            judged = _judge_ratings(config, task, units)
            ratings = {name: {} for name in units_by_config}
            for row in judged["records"].values():
                ratings[row["konfiguracja"]][row["id_twierdzenia"]] = row["ocena"]
            report = build_faithfulness_report(ratings, units_by_config, coverage, groups, stats)
            report["judge_coverage"] = {k: v for k, v in judged.items() if k != "records"}
        else:
            raise ValueError("Unknown evaluation report")
    except (FileNotFoundError, ValueError) as error:
        report = {"task": task, "complete": False, "status": "input_error",
                  "planned_count": len(references) if references else None,
                  "planned_ids": sorted(references), "blockers": [f"{type(error).__name__}: {error}"]}
    report["part"] = config["czesc"]
    report["provenance"] = _provenance(config)
    report["statistics"] = {"n_resamples": stats.n_resamples, "seed": stats.seed,
                            "confidence_level": stats.confidence_level}
    _write_report(report, config["raporty"][task])
    print(f"{task}: complete={report['complete']}; raport {config['raporty'][task]}.json / .md")
    if not report["complete"]:
        print("Braki pozostają jawne w raporcie; porównanie końcowe wstrzymane.")
    return report
