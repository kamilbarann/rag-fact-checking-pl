"""Recover article metadata by exact URL and describe the 77-claim test set.

No human source-type/stability labels are inferred, no model is called and no
inferential test is performed. The original evaluation export stays unchanged.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from src.evaluation.dzienniki import read_journal
from src.evaluation.metryki import normalized_verdict_rows
from src.evaluation.werdykty_koncowe import InputFiles, jsonl, point_counts, require
from src.pipeline.contracts import normalize_query

CONFIG = Path("config/ewaluacja_testowa.yaml")
ARCHIVE = Path("data/corpus/demagog_records.jsonl")
JUDGE_REPORT = Path("data/reports/sedzia-koncowe-20260914/report.json")
PARTS = {"fake_news": "analizy fałszywych treści",
         "wypowiedzi": "oceny wypowiedzi osób publicznych"}
METRICS = {"overall_accuracy": "poprawność ogólna",
           "selective_accuracy": "trafność selektywna", "abstention_rate": "abstencje"}


def url_part(url):
    parsed = urlsplit(url)
    require(parsed.scheme in {"http", "https"} and parsed.hostname == "demagog.org.pl",
            "Unexpected archive URL host")
    segment = parsed.path.strip("/").split("/")[0]
    require(segment in PARTS, f"Unknown archive URL segment: {segment}")
    return segment


def recover_metadata(plan, archive_rows):
    """Join only grupa == url. Multiple claims on a page must agree."""
    urls = {r["grupa"] for r in plan.values()}
    by_url = defaultdict(list)
    for number, row in archive_rows:
        if row.get("url") in urls:
            # Neither source claim text/ID nor its verdict participates in this join.
            by_url[row["url"]].append((number, row.get("published_at"), row.get("part")))
    recovered, missing_dates, missing_parts = {}, [], []
    for cid, row in plan.items():
        url = row["grupa"]
        matches = by_url[url]
        require(matches, f"No archive match for article URL: {url}")
        dates = {d for _, d, _ in matches}
        parts = {p for _, _, p in matches}
        require(len(dates) == 1, f"Conflicting publication dates on article URL: {url}")
        require(len(parts) == 1, f"Conflicting archive parts on article URL: {url}")
        published = next(iter(dates))
        part = next(iter(parts))
        if published is not None:
            require(isinstance(published, str) and date.fromisoformat(published).isoformat() == published,
                    f"Invalid publication date: {url}")
        else:
            missing_dates.append(cid)
        if part:
            require(part in PARTS and part == url_part(url), f"Archive part contradicts URL: {url}")
            method = "explicit_archive_part"
        else:
            part, method = url_part(url), "url_first_path_segment"
        if not part:
            missing_parts.append(cid)
        recovered[cid] = {"id_twierdzenia": cid, "article_url": url,
                          "published_at": published, "archive_part": part,
                          "archive_part_method": method, "archive_line_numbers": [n for n, _, _ in matches]}
    coverage = {
        "publication_date": {"numerator": len(plan)-len(missing_dates), "denominator": len(plan), "missing_ids": missing_dates},
        "archive_part": {"numerator": len(plan)-len(missing_parts), "denominator": len(plan), "missing_ids": missing_parts},
        "matched_urls": len(by_url), "matched_archive_rows": sum(map(len, by_url.values())),
        "archive_rows_per_url": dict(sorted(Counter(map(len, by_url.values())).items())),
        "url_fallback_count": sum(r["archive_part_method"] != "explicit_archive_part" for r in recovered.values()),
    }
    return recovered, coverage


def date_cohorts(metadata):
    """Closest-to-half split, earlier boundary wins ties; same-day ties stay together."""
    require(all(r["published_at"] for r in metadata.values()), "Incomplete publication dates")
    ordered = sorted(metadata, key=lambda cid: (metadata[cid]["published_at"], cid))
    boundaries = [i for i in range(1, len(ordered))
                  if metadata[ordered[i-1]]["published_at"] != metadata[ordered[i]]["published_at"]]
    require(boundaries, "Two date cohorts cannot be formed without splitting an identical publication date")
    split = min(boundaries, key=lambda i: (abs(2*i-len(ordered)), i))
    cohorts = {}
    for name, ids in (("earlier", ordered[:split]), ("later", ordered[split:])):
        cohorts[name] = {"ids": ids, "numerator": len(ids), "denominator": len(ordered),
                         "date_min": metadata[ids[0]]["published_at"], "date_max": metadata[ids[-1]]["published_at"]}
    return cohorts


def counted(numerator, denominator):
    require(0 <= numerator <= denominator, "Invalid metric counts")
    # The author requested counts alone below ten, including a small selective denominator.
    return {"numerator": numerator, "denominator": denominator,
            "estimate": numerator/denominator if denominator >= 10 else None,
            "status": "descriptive_only" if denominator >= 10 else "not_interpretable_n_below_10"}


def verdict_metrics(observations, ids):
    rows = [observations[cid] for cid in sorted(ids)]
    result = {}
    for name in METRICS:
        values = point_counts(rows, "accuracy_all" if name == "overall_accuracy" else name)
        result[name] = {**counted(values["numerator"], values["denominator"]),
                        "claim_ids": values["denominator_claim_ids"],
                        "n_article_groups": values["n_groups_in_denominator"]}
    return result


def compute(plan, metadata, pool_hits, runs):
    sections = {}
    for part, label in PARTS.items():
        ids = sorted(cid for cid, row in metadata.items() if row["archive_part"] == part)
        sections[part] = {"label": label, "claim_ids": ids, "n_claims": len(ids),
                          "n_article_groups": len({plan[cid]["grupa"] for cid in ids}),
                          "hit20": counted(sum(pool_hits[cid] for cid in ids), len(ids)),
                          "configurations": {name: verdict_metrics(obs, ids) for name, obs in runs.items()}}
    cohorts = date_cohorts(metadata)
    for cohort in cohorts.values():
        ids = cohort["ids"]
        cohort["n_article_groups"] = len({plan[cid]["grupa"] for cid in ids})
        cohort["reference_counts"] = dict(Counter(plan[cid]["werdykt_mapped"] for cid in ids))
        cohort["archive_counts"] = dict(Counter(metadata[cid]["archive_part"] for cid in ids))
        cohort["accuracy"] = {name: verdict_metrics(runs[name], ids)["overall_accuracy"] for name in ("B-LLM", "G-LLM")}
    return {"archive_sections": sections, "exploratory_date_cohorts": cohorts}


def cell(metric):
    fraction = f"{metric['numerator']}/{metric['denominator']}"
    return (fraction + " — nieinterpretowalne (mianownik <10)" if metric["estimate"] is None
            else f"{fraction} = {100*metric['estimate']:.2f}%")


def markdown(report):
    coverage, analyses = report["coverage"], report["analyses"]
    lines = ["# Diagnostyka części głównej po odzyskaniu metadanych", "",
             f"Obliczenia UTC: {report['created_at_utc']}; commit: `{report['analysis_commit']}`.", "",
             "## Odzysk i pokrycie", "",
             "Źródło: `data/corpus/demagog_records.jsonl`, archiwum rekordów scrapera przed kwalifikacją. "
             "Wyłącznie dokładne złączenie `twierdzenia_testowe.grupa == demagog_records.url`, "
             "bez normalizacji lub podobieństwa adresów oraz bez dopasowywania tekstów i werdyktów. "
             f"Złączono {coverage['matched_urls']}/77 URL; odpowiada im {coverage['matched_archive_rows']} wierszy archiwum. "
             "Kilka rekordów na URL oznacza kilka twierdzeń w jednym opracowaniu; wszystkie daty i pola part "
             "w obrębie każdego URL są zgodne.", "",
             "| Pole | Pokrycie |", "|---|---:|",
             f"| Data publikacji opracowania | {coverage['publication_date']['numerator']}/77 |",
             f"| Część archiwum | {coverage['archive_part']['numerator']}/77 |", "",
             "Data pochodzi z istniejącego `published_at`. Scraper odczytuje JSON-LD `WebPage.datePublished`, "
             "a w jego braku `ClaimReview.datePublished`, z dokładnością do dnia. Nie jest to data "
             "pobrania ani `dateModified`; nie rekonstruowano daty z treści twierdzenia lub URL.", "",
             "Część archiwum pochodzi z jawnego `part`: `fake_news` → analizy fałszywych treści; "
             "`wypowiedzi` → oceny wypowiedzi osób publicznych. Sprawdzono zgodność z pierwszym segmentem "
             f"ścieżki URL. Wyprowadzanie części wyłącznie z URL było potrzebne dla {coverage['url_fallback_count']}/77 ID. "
             "Reguła awaryjna, gdy brak jawnego pola, dopuszcza tylko te dwa segmenty w domenie demagog.org.pl; "
             "nieznany segment lub sprzeczność zatrzymuje analizę.", "",
             "Odzyskane wartości i numery wierszy źródłowych zapisano w `metadane.jsonl`; oryginalny eksport "
             "`data/eval/twierdzenia_testowe.jsonl` nie został nadpisany. Typów źródeł i stabilności czasowej "
             "nie klasyfikowano i nie dodano ich do metadanych. Wcześniejsze 0/77 odnosiło się do braku pól "
             "w samym eksporcie; ten raport dokumentuje osobno później autoryzowany odzysk z archiwum.", "",
             "## Hit@20 według części archiwum", "",
             "| Część archiwum | Twierdzenia / całość | Grupy URL | Hit@20 |", "|---|---:|---:|---:|"]
    for section in analyses["archive_sections"].values():
        lines.append(f"| {section['label']} | {section['n_claims']}/77 | {section['n_article_groups']} | {cell(section['hit20'])} |")
    lines.extend(["", "Hit@20 to udział twierdzeń z co najmniej jednym fragmentem ocenionym jako równoważny "
                  "w zapisanej puli 20. Jest wspólny dla konfiguracji generatorów; nie liczono czterech "
                  "kopii tej samej metryki. Obejmuje dostępność dowodu w puli przy zastosowanym wyszukiwaniu "
                  "oraz oceny sędziego. Walidacja sędziego: kappa par 221/511 = 0,432485 przy zgodności 571/600, "
                  "poniżej przyjętego progu 0,7; rozbicie wymaga tej samej ostrożności co raport H2.", "",
                  "## Werdykty według części archiwum", "",
                  "Poprawność ogólna: poprawne / wszystkie twierdzenia podzbioru; błędy strukturalne "
                  "i abstencje nie są poprawnym rozstrzygnięciem. Trafność selektywna: poprawne / rozstrzygnięte. "
                  "Abstencje: nierozstrzygnięte / wszystkie; błąd strukturalny nie jest abstencją. "
                  "Przy mianowniku <10 podano tylko licznik/mianownik i oznaczenie nieinterpretowalności, "
                  "również gdy mały jest wyłącznie mianownik selektywny.", "",
                  "| Część archiwum | Konfiguracja | Poprawność ogólna | Trafność selektywna | Abstencje |",
                  "|---|---|---:|---:|---:|"])
    for section in analyses["archive_sections"].values():
        for name, metrics in section["configurations"].items():
            lines.append(f"| {section['label']} | {name} | " + " | ".join(cell(metrics[m]) for m in METRICS) + " |")
    lines.extend(["", "## Dwie kohorty dat — analiza eksploracyjna", "",
                  "Reguła tej analizy eksploracyjnej została ustalona po eksperymencie, przed obliczeniem "
                  "wyników kohort; nie była częścią zamrożonego protokołu. Sortowanie po dacie publikacji, "
                  "granica minimalizująca różnicę liczebności. Nie rozdzielamy tej samej daty. Przy równie "
                  "dobrych granicach wybieramy wcześniejszą (mniejsza starsza kohorta). Wyniki modeli "
                  "nie uczestniczą w wyznaczaniu granicy; nie ustalano jej względem deklarowanych dat treningu modeli.", "",
                  "| Kohorta | Daty publikacji (włącznie) | Twierdzenia / całość | B-LLM: poprawne / wszystkie | G-LLM: poprawne / wszystkie |",
                  "|---|---|---:|---:|---:|"])
    for name, cohort in analyses["exploratory_date_cohorts"].items():
        label = "wcześniejsza" if name == "earlier" else "późniejsza"
        lines.append(f"| {label} | {cohort['date_min']} – {cohort['date_max']} | {cohort['numerator']}/{cohort['denominator']} | "
                     f"{cell(cohort['accuracy']['B-LLM'])} | {cell(cohort['accuracy']['G-LLM'])} |")
    lines.extend(["", "Skład kohort (liczebności pomocnicze, bez interpretowania małych podgrup):", "",
                  "| Kohorta | Fałszywe | Prawdziwe | Analizy fałszywych treści | Oceny wypowiedzi |",
                  "|---|---:|---:|---:|---:|"])
    for name, cohort in analyses["exploratory_date_cohorts"].items():
        n = cohort["numerator"]
        vals = [cohort["reference_counts"].get(k, 0) for k in ("obalone", "potwierdzone")]
        vals += [cohort["archive_counts"].get(k, 0) for k in PARTS]
        lines.append(f"| {'wcześniejsza' if name == 'earlier' else 'późniejsza'} | " + " | ".join(f"{v}/{n}" for v in vals) + " |")
    lines.extend(["", "Zależność od daty opracowania może służyć jedynie jako przesłanka eksploracyjna. "
                  "Nie identyfikuje kontaminacji ani zapamiętania werdyktu: data opracowania nie musi "
                  "być datą pierwszego pojawienia się twierdzenia lub faktu w sieci, a kohorty mogą różnić "
                  "się tematyką, trudnością, prawdziwością i częścią archiwum. Nie wykonano testów istotności "
                  "ani nie dopasowywano granic do poprawności modeli.", "",
                  "## Proweniencja i kontrola", "",
                  "77/77 ID głównego planu, 308/308 zamkniętych wyników generatorów, 1540/1540 ocen par H2. "
                  "Przebiegi zidentyfikowano po nagłówku; nagłówki i H3 nie są jednostkami analizy. "
                  "Sumy źródeł porównano z poprzednio zweryfikowanym raportem sędziego, a Hit@20 "
                  "odtworzono z ocen par i puli oraz porównano po ID z tamtym raportem. "
                  "Pełne liczniki, mianowniki, ID i sumy plików są w `report.json`. "
                  "Nie zmieniono konfiguracji, promptów, dzienników ani etykiet i nie uruchamiano modeli.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output exists; refusing to overwrite")
    inputs = InputFiles()
    inputs.add(CONFIG)
    inputs.add(ARCHIVE)
    cfg = yaml.safe_load(CONFIG.read_text())
    inputs.add(cfg["twierdzenia"])
    rows = jsonl(cfg["twierdzenia"])
    plan = {r["id_twierdzenia"]: r for r in rows}
    require(len(plan) == len(rows) == 77, "Expected 77 unique main-test claims")
    with ARCHIVE.open(encoding="utf-8") as handle:
        metadata, coverage = recover_metadata(plan, ((n, json.loads(line)) for n, line in enumerate(handle, 1) if line.strip()))
    require(all(not coverage[k]["missing_ids"] for k in ("publication_date", "archive_part")),
            f"Incomplete recovered metadata; dependent analyses cannot proceed: {coverage}")
    cohorts = date_cohorts(metadata)  # Establish boundaries before loading model outcomes.
    inputs.add(JUDGE_REPORT)
    previous = json.loads(JUDGE_REPORT.read_text())
    evidence_path = cfg["zadania"]["hit"]["wejscie"]
    judge_path = cfg["zadania"]["hit"]["dziennik"]
    for path in (str(CONFIG), str(ARCHIVE), cfg["twierdzenia"], evidence_path, judge_path):
        inputs.add(path, previous["inputs"][path]["sha256"])
    evidence = jsonl(evidence_path)
    require(evidence[0]["record_type"] == "evidence_run", "Invalid evidence header")
    pools = {}
    for row in evidence[1:]:
        require(row["record_type"] == "evidence" and row["id_twierdzenia"] not in pools, "Duplicate/unknown evidence row")
        pools[row["id_twierdzenia"]] = {c["id_fragmentu"] for c in row["kandydaci"]}
    require(set(pools) == set(plan) and all(len(p) == 20 for p in pools.values()), "Incomplete candidate pools")
    ratings = {}
    for row in jsonl(judge_path):
        require(row["id_przebiegu"] == cfg["zadania"]["hit"]["id_przebiegu"] and not row.get("blad"), "Invalid H2 judge row")
        for fid, value in row["ocena"].items():
            key = row["id_twierdzenia"], fid
            require(key not in ratings and type(value["rownowazny"]) is bool, "Invalid/duplicate H2 pair")
            ratings[key] = value["rownowazny"]
    require(set(ratings) == {(cid, fid) for cid, fids in pools.items() for fid in fids}, "Incomplete H2 rating coverage")
    hits = {cid: any(ratings[(cid, fid)] for fid in fids) for cid, fids in pools.items()}
    require(hits == previous["metrics"]["hit"]["observations"]["pool20"], "H2 differs from validated report")
    runs = {}
    for name, spec in cfg["konfiguracje"].items():
        inputs.add(spec["dziennik"], previous["inputs"][spec["dziennik"]]["sha256"])
        view = read_journal(spec["dziennik"], spec["id_przebiegu"], schema=spec["schemat"])
        require(view.header["nazwa_konfiguracji"] == name and view.coverage(plan)["complete"], "Invalid configuration/coverage")
        require(view.header["claims_sha256"] == inputs.files[cfg["twierdzenia"]]["sha256"], "Different generator claim plan")
        for cid, row in view.records.items():
            require(row["uwzglednic_w_metrykach"] is True and normalize_query(row["twierdzenie"]) == normalize_query(plan[cid]["tekst_twierdzenia"]), "Generator input mismatch")
        normalized = normalized_verdict_rows(view, {cid: r["werdykt_mapped"] for cid, r in plan.items()})
        runs[name] = {r["id_twierdzenia"]: {**r, "article_url": plan[r["id_twierdzenia"]]["grupa"]} for r in normalized}
    require(set(runs) == {"B-RAG", "B-LLM", "G-RAG", "G-LLM"}, "Incomplete configurations")
    analyses = compute(plan, metadata, hits, runs)
    require({k: v["ids"] for k, v in cohorts.items()} == {k: v["ids"] for k, v in analyses["exploratory_date_cohorts"].items()}, "Cohort boundaries changed")
    for path in (Path(__file__).resolve().relative_to(Path.cwd()), Path("src/corpus/demagog.py"),
                 Path("src/evaluation/werdykty_koncowe.py"), Path("src/evaluation/metryki.py"), Path("src/evaluation/dzienniki.py")):
        inputs.add(path)
    inputs.verify_unchanged()
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "analysis_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "coverage": coverage, "metadata": metadata, "analyses": analyses,
              "date_cohort_rule": "minimize abs(2*n_earlier-N) over distinct-date boundaries; earliest boundary breaks ties",
              "metadata_join": "exact plan.grupa == archive.url; page metadata must agree across all matching source rows",
              "low_denominator_cutoff": 10, "significance_tests": False, "bootstrap": False,
              "unrecovered_fields": ["source_categories", "temporal_stability"], "inputs": inputs.files}
    args.output.mkdir(parents=True)
    (args.output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (args.output/"metadane.jsonl").write_text("".join(json.dumps(metadata[cid], ensure_ascii=False)+"\n" for cid in sorted(metadata)), encoding="utf-8")
    (args.output/"report.md").write_text(markdown(report), encoding="utf-8")
    print(f"Saved {args.output}; publication_date=77/77, archive_part=77/77")


if __name__ == "__main__":
    main()
