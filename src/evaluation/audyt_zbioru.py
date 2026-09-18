"""Audit coded samples and propose a grouped split without changing their labels.

The default writes only an audit. Final dataset export needs explicit approval.
Repeat preparation writes only blind text after the procedure is approved;
preparation never implies that the required 24-hour interval has elapsed.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import hashlib
import io
import json
import math
import platform
import random
import unicodedata
from pathlib import Path

import yaml

from src.evaluation.koder import ROW_COLUMNS, outcome
from src.evaluation.probki import claim_id
from src.evaluation.zbior import Claim, build_groups, reference_group

CONFIG = Path("config/audyt_zbioru.yaml")
BINARY = {"potwierdzone", "obalone"}


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or duplicate CSV headers: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"CSV row width differs from header: {path}")
    return fields, rows


def keyed(rows, name):
    result = {}
    for row in rows:
        cid = row.get("id_twierdzenia")
        if not isinstance(cid, str) or not cid or cid in result:
            raise ValueError(f"Missing or duplicate claim ID in {name}")
        result[cid] = row
    return result


def coding_errors(row, domains):
    """Validate the existing stopping rule, not an interpretation of claim text."""
    errors = []
    a, b = row["A"], row["B"]
    signals = [row[f"C{i}"] for i in range(1, 5)]
    if a not in {"tak", "nie", "graniczne"}:
        errors.append("invalid_A")
    if a == "nie":
        if b or row["domena"] or any(signals):
            errors.append("fields_after_negative_A")
    else:
        if b not in {"tak", "nie", "graniczne"}:
            errors.append("missing_or_invalid_B")
        if row["domena"] not in domains and not (a == "graniczne" and row["domena"] == "brak_domeny"):
            errors.append("missing_or_invalid_domain")
        if b == "nie":
            if any(signals):
                errors.append("fields_after_negative_B")
        elif any(s not in {"0", "1", "?"} for s in signals):
            errors.append("missing_or_invalid_C")
    expected = outcome(a, b or None, signals if any(signals) else None)
    if row["wynik"] != expected:
        errors.append("outcome_disagrees_with_ABC")
    if row["czas_sekundy"]:
        try:
            duration = float(row["czas_sekundy"])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError
        except ValueError:
            errors.append("invalid_duration")
    return errors


def normalized_text(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def summarize(ids, labels, records):
    ids = sorted(ids)
    sizes = collections.Counter(records[cid]["url"] for cid in ids)
    def count(function):
        return dict(sorted(collections.Counter(function(cid) for cid in ids).items()))
    return {"claims": len(ids), "articles": len(sizes),
            "group_sizes": {str(size): count for size, count in sorted(collections.Counter(sizes.values()).items())},
            "largest_group": max(sizes.values(), default=0),
            "domains": count(lambda cid: labels[cid]["domena"] or "not_assigned"),
            "verdicts": count(lambda cid: records[cid]["verdict"]),
            "mapped_verdicts": count(lambda cid: records[cid]["verdict_mapped"] or "exploratory"),
            "domain_by_verdict": {domain: dict(sorted(collections.Counter(records[cid]["verdict"]
                for cid in ids if labels[cid]["domena"] == domain).items()))
                for domain in sorted({labels[cid]["domena"] for cid in ids})}}


def proposed_split(claims, minimum, seed):
    """Largest-remainder verdict quotas; seeded whole-group subset selection.

    A stratum takes the smallest reachable count at least its quota. No retry
    with another seed or inspection of system outcomes is allowed. Large groups
    can overshoot the minimum and are reported intact.
    """
    if type(minimum) is not int or minimum < 1 or len(claims) < minimum:
        raise ValueError("Not enough eligible main claims for the development minimum")
    if len({claim.id for claim in claims}) != len(claims):
        raise ValueError("Duplicate main claim IDs")
    if any(claim.werdykt_mapped not in BINARY for claim in claims):
        raise ValueError("Main split accepts only explicitly binary verdicts")
    strata = collections.defaultdict(list)
    for group in build_groups(claims):
        strata[group.stratum].append(group)
    sizes = {key: sum(len(group.claims) for group in groups) for key, groups in strata.items()}
    total = sum(sizes.values())
    quotas = {key: minimum * n // total for key, n in sizes.items()}
    order = sorted(sizes, key=lambda key: (-(minimum * sizes[key] % total), key))
    for key in order[:minimum - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)
    selected = set()
    for key in sorted(strata):
        groups = list(strata[key])
        rng.shuffle(groups)
        reachable = {0: ()}
        for group in groups:
            for count, chosen in list(reachable.items()):
                reachable.setdefault(count + len(group.claims), (*chosen, group.key))
        target = min(count for count in reachable if count >= quotas[key])
        selected.update(reachable[target])
    development = {claim.id for claim in claims if claim.grupa in selected}
    test = {claim.id for claim in claims} - development
    if {claim.grupa for claim in claims if claim.id in test} & selected:
        raise AssertionError("Article spans development and test")
    return development, test, quotas


def audit(config, config_path=CONFIG):
    inputs = {str(config_path), config["records"], config["domains"], config["codebook"],
              "config/zbior.yaml", "src/index/kontrola.py"}
    records = {}
    for line in Path(config["records"]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = claim_id(row)
        if cid in records:
            raise ValueError("Ambiguous Demagog source ID")
        records[cid] = row
    domains = yaml.safe_load(Path(config["domains"]).read_text())["domeny"]
    labels, parts = {}, []
    for part in config["parts"]:
        inputs.update(part[key] for key in ("coding", "sample", "key"))
        fields, rows = csv_rows(part["coding"])
        if fields != ROW_COLUMNS:
            raise ValueError(f"Coding schema differs: {part['name']}")
        coding = keyed(rows, part["coding"])
        sample = keyed(csv_rows(part["sample"])[1], part["sample"])
        key = keyed(csv_rows(part["key"])[1], part["key"])
        if not (len(rows) == part["expected"] and set(coding) == set(sample) == set(key)):
            raise ValueError(f"Coding/sample/key ID coverage differs: {part['name']}")
        if labels.keys() & coding.keys():
            raise ValueError("Coding parts overlap")
        issues = {}
        for cid, row in coding.items():
            if cid not in records or not records[cid].get("admission_route"):
                raise ValueError("Expected sampled record absent from admitted Demagog source")
            source = records[cid]
            if sample[cid]["tekst_twierdzenia"] != source["claim"]:
                raise ValueError("Original sample text changed relative to Demagog source")
            if key[cid]["url"] != source["url"] or int(key[cid]["claim_index"]) != source["claim_index"]:
                raise ValueError("Sample key points to another Demagog source")
            errors = coding_errors(row, domains)
            if errors:
                issues[cid] = errors  # IDs/reasons only; never expose reference labels here.
        if issues:
            raise ValueError(f"Coding validation errors (labels unchanged): {issues}")
        raw = Path(part["coding"]).read_bytes()
        parts.append({"name": part["name"], "file": part["coding"], "count": len(rows),
                      "bom": raw.startswith(b"\xef\xbb\xbf"), "sha256": hashlib.sha256(raw).hexdigest(),
                      "ids_match": True, "order_matches_sample": list(coding) == list(sample),
                      "outcomes": dict(collections.Counter(row["wynik"] for row in rows)),
                      "missing_times": sum(not row["czas_sekundy"] for row in rows),
                      "validation_errors": issues})
        labels.update(coding)
    all_ids = set(labels)
    qualified = {cid for cid, row in labels.items() if row["wynik"] == "spelnia"}
    main = {cid for cid in qualified if records[cid]["verdict_mapped"] in BINARY}
    exploratory = qualified - main
    reference_raw = {claim.id for claim in reference_group(labels, records)}
    overlap = main & reference_raw
    if config["proposal"]["reference_policy"] != "main_priority":
        raise ValueError("Unsupported reference policy; resolve the definition before export")
    reference = reference_raw - main
    # Labels remain intact: routing into a resource never recodes A, B or C.
    resources = {"main": main, "reference": reference, "exploratory": exploratory}
    exposure = {}
    for path in config["prior_samples"]:
        inputs.add(path)
        exposure[path] = set(keyed(csv_rows(path)[1], path))
    for pattern in config["prior_journal_globs"]:
        for path in sorted(glob.glob(pattern)):
            inputs.add(path)
            rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
            exposure[path] = {row["id_twierdzenia"] for row in rows if "id_twierdzenia" in row}
    prior_ids = set().union(*exposure.values())
    ann = config["ann_reconstruction"]
    if ann["rule"] != "evenly_spaced_v1":
        raise ValueError("Unsupported historical ANN reconstruction")
    inputs.update([ann["sample"], ann["evidence"]])
    ann_rows = csv_rows(ann["sample"])[1]
    step = max(1, len(ann_rows) // ann["count"])
    ann_ids = {row["id_twierdzenia"] for row in ann_rows[::step][:ann["count"]]}
    excluded_ids = prior_ids | (ann_ids if ann["include_in_exclusions"] else set())
    if excluded_ids - records.keys():
        raise ValueError("Cannot resolve an earlier claim to its article")
    excluded_urls = {records[cid]["url"] for cid in excluded_ids}
    exposure["reconstructed_ann_50"] = ann_ids
    exposure_report = {}
    for path, ids in exposure.items():
        urls = {records[cid]["url"] for cid in ids}
        exposure_report[path] = {"claims": len(ids), "articles": len(urls),
            "direct_overlap_900": len(ids & all_ids),
            "article_overlap_900": len(urls & {records[cid]["url"] for cid in all_ids}),
            "affected": {name: sorted(cid for cid in members if records[cid]["url"] in urls)
                         for name, members in resources.items()}}
    quarantined = {name: ids & {cid for cid in ids if records[cid]["url"] in excluded_urls}
                   for name, ids in resources.items()}
    clean = {name: ids - quarantined[name] for name, ids in resources.items()}
    claims = [Claim(cid, records[cid]["url"], records[cid]["verdict"], records[cid]["verdict_mapped"],
                    labels[cid]["wynik"], labels[cid]["domena"]) for cid in sorted(clean["main"])]
    dev, test, quotas = proposed_split(claims, config["proposal"]["development_minimum"], config["proposal"]["seed"])
    dev_urls = {records[cid]["url"] for cid in dev}
    assignments = {"main_development": dev, "main_test": test}
    for name in ("reference", "exploratory"):
        assignments[f"{name}_development"] = {cid for cid in clean[name] if records[cid]["url"] in dev_urls}
        assignments[f"{name}_test"] = clean[name] - assignments[f"{name}_development"]
    all_dev = set().union(*(ids for name, ids in assignments.items() if name.endswith("development")))
    all_test = set().union(*(ids for name, ids in assignments.items() if name.endswith("test")))
    test_urls = {records[cid]["url"] for cid in all_test}
    if all_dev & all_test or dev_urls & test_urls or (dev_urls | test_urls) & excluded_urls:
        raise AssertionError("Cross-resource article contamination")
    if main & reference or main & exploratory or reference & exploratory:
        raise AssertionError("Resource IDs overlap")
    prior_texts = {normalized_text(records[cid]["claim"]) for cid in excluded_ids}
    repeated_texts = {name: sorted(cid for cid in ids if normalized_text(records[cid]["claim"]) in prior_texts)
                      for name, ids in clean.items()}
    texts = collections.defaultdict(list)
    for cid in all_dev | all_test:
        texts[normalized_text(records[cid]["claim"])].append(cid)
    cross_text = [sorted(ids) for ids in texts.values() if set(ids) & all_dev and set(ids) & all_test]
    report = {"schema_version": 1, "purpose": "audit_and_split_proposal_not_final_export",
        "configuration": config, "configuration_path": str(config_path),
        "parts": parts, "source_records": len(records), "coding_provenance": config["provenance"],
        "funnel": {"expected": sum(p["expected"] for p in config["parts"]), "unique": len(labels),
                   "A_yes": sum(r["A"] == "tak" for r in labels.values()),
                   "A_and_B_yes": sum(r["A"] == r["B"] == "tak" for r in labels.values()),
                   "outcomes": dict(collections.Counter(row["wynik"] for row in labels.values())),
                   "missing_times": sum(not row["czas_sekundy"] for row in labels.values())},
        "summaries": {name: summarize(ids, labels, records) for name, ids in
            {"all_900": all_ids, "qualified": qualified, **resources, "reference_before_priority": reference_raw,
             "main_reference_overlap": overlap}.items()},
        "borderline_ids": sorted(cid for cid, row in labels.items() if row["wynik"] == "graniczne"),
        "exposure": exposure_report, "earlier_unique_claims": len(prior_ids),
        "ann_provenance": "Reconstructed from documented count and current sampling rule; no historical ID journal",
        "excluded_articles": sorted(excluded_urls), "quarantined": {k: sorted(v) for k, v in quarantined.items()},
        "clean": {name: summarize(ids, labels, records) for name, ids in clean.items()},
        "proposal": {"status": config["proposal"]["status"], "seed": config["proposal"]["seed"],
            "rng": "random.Random/MT19937/shuffle", "python": platform.python_version(),
            "rule": "largest-remainder verdict quotas, smallest reachable whole-group count >= quota",
            "quotas": quotas, "ids": {name: sorted(ids) for name, ids in assignments.items()},
            "summaries": {name: summarize(ids, labels, records) for name, ids in assignments.items()},
            "article_overlap_development_test": len(dev_urls & test_urls),
            "overlap_earlier_articles": len((dev_urls | test_urls) & excluded_urls),
            "exact_text_overlap_with_earlier": repeated_texts, "exact_text_overlap_dev_test": cross_text,
            "event_equivalence_review": "not_established_by_URL_or_exact_text_checks"},
        "repeat": config["repeat"],
        "inputs_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(inputs)},
        "implementation_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path("src/evaluation/koder.py"), Path("src/evaluation/zbior.py")]}}
    return report, labels, records


def write_new_files(files):
    """Preflight every destination; reruns accept identical bytes, never overwrite."""
    for path, content in files.items():
        if Path(path).exists() and Path(path).read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite a different artifact: {path}")
    for path, content in files.items():
        p = Path(path)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as handle:
                handle.write(content)


def prepare_repeat(config, report, labels, records):
    spec, provenance = config["repeat"], config["provenance"]
    if (spec["status"] != "approved" or spec["frame"] != "all_900" or spec["count"] != 30
            or len(labels) != 900 or not provenance["codebook_version_confirmed"]
            or provenance["assessment_origin"] != "researcher_independent"):
        raise ValueError("Repeat procedure, origin and stable codebook must be established first")
    # Sampling across ALL outcomes; no label or verdict is consulted by the draw.
    chosen = random.Random(spec["seed"]).sample(sorted(labels), spec["count"])
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["id_twierdzenia", "tekst_twierdzenia"])
    writer.writerows((cid, records[cid]["claim"]) for cid in chosen)
    content = buffer.getvalue().encode("utf-8")
    manifest = {"purpose": "blind_repeat_preparation_not_completed_coding", "frame": "all_900",
        "frame_count": len(labels), "count": len(chosen), "seed": spec["seed"],
        "rng": "random.Random/MT19937/sample", "python": platform.python_version(),
        "frame_order": "sorted permanent claim IDs", "codebook_version": 3,
        "codebook_sha256": report["inputs_sha256"][config["codebook"]],
        "origin": provenance, "minimum_24h_confirmed": spec["minimum_24h_confirmed"],
        "coding_condition": "Do not start until at least 24 hours since last contact with selected material",
        "input_sha256": {part["file"]: part["sha256"] for part in report["parts"]},
        "sample_sha256": hashlib.sha256(content).hexdigest()}
    write_new_files({spec["output"]: content,
        str(Path(spec["output"]).with_suffix(".manifest.json")): json.dumps(manifest, ensure_ascii=False, indent=2).encode()+b"\n"})


def export(config, report, labels, records):
    if config["proposal"]["status"] != "approved" or config["proposal"]["final_export_approved"] is not True:
        raise ValueError("Final export needs explicit approval after review of the audit")
    if not config["provenance"]["codebook_version_confirmed"]:
        raise ValueError("The coding instrument has not been confirmed")
    reviewed = json.loads(Path(config["report"]).read_text(encoding="utf-8"))
    def input_hashes(snapshot):
        return {path: value for path, value in snapshot["inputs_sha256"].items()
                if path != snapshot["configuration_path"]}
    if (input_hashes(reviewed) != input_hashes(report)
            or reviewed["implementation_sha256"] != report["implementation_sha256"]
            or reviewed["proposal"] != report["proposal"]):
        raise ValueError("Inputs or split changed since the reviewed audit; review a new proposal")
    if any(report["proposal"]["exact_text_overlap_with_earlier"].values()) or report["proposal"]["exact_text_overlap_dev_test"]:
        raise ValueError("Resolve cross-article identical claims before export")
    ids = report["proposal"]["ids"]
    def row(cid):
        return {"id_twierdzenia": cid, "tekst_twierdzenia": records[cid]["claim"],
                "grupa": records[cid]["url"], "domena": labels[cid]["domena"],
                "werdykt": records[cid]["verdict"], "werdykt_mapped": records[cid]["verdict_mapped"],
                "wynik": labels[cid]["wynik"], "sygnaly": {f"C{i}": labels[cid][f"C{i}"] for i in range(1, 5)}}
    def jsonl(items):
        return ("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)).encode()
    out = config["outputs"]
    files = {out["development"]: jsonl(row(cid) for cid in ids["main_development"]),
             out["test"]: jsonl(row(cid) for cid in ids["main_test"])}
    for name in ("reference", "exploratory"):
        files[out[name]] = jsonl({**row(cid), "czesc": part} for part in ("development", "test")
                                 for cid in ids[f"{name}_{part}"])
    # H3 sees only development candidates, never pilot or reference-group substitutes.
    files[out["h3"]] = jsonl({k: row(cid)[k] for k in
        ("id_twierdzenia", "tekst_twierdzenia", "domena", "grupa")} for cid in ids["main_development"])
    files[out["split"]] = json.dumps({"proposal": report["proposal"],
        "inputs_sha256": report["inputs_sha256"], "coding_provenance": config["provenance"]}, ensure_ascii=False, indent=2).encode()+b"\n"
    write_new_files(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--stage", choices=["audit", "repeat", "export"], default="audit")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report, labels, records = audit(config, args.config)
    if args.stage == "repeat":
        prepare_repeat(config, report, labels, records)
        print(f"Blind repeat prepared: {config['repeat']['output']}; 24-hour condition remains separate.")
    elif args.stage == "export":
        export(config, report, labels, records)
        print("Approved datasets exported. No model, freeze or final test was run.")
    else:
        path = Path(config["report"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(json.dumps({"report": str(path), "funnel": report["funnel"],
                          "clean": {k: v["claims"] for k, v in report["clean"].items()},
                          "proposal": {k: len(v) for k, v in report["proposal"]["ids"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
