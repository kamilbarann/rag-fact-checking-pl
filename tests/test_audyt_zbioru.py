"""Synthetic controls for sample audit, grouped split and guarded exports."""
import copy
import csv
import json
import random

import pytest
import yaml

from src.evaluation import audyt_zbioru as audit
from src.evaluation.koder import ROW_COLUMNS
from src.evaluation.probki import claim_id
from src.evaluation.zbior import Claim


def label(cid, **changes):
    row = dict.fromkeys(ROW_COLUMNS, "")
    row.update(id_twierdzenia=cid, A="tak", B="tak", C1="1", C2="0", C3="0", C4="0",
               wynik="spelnia", domena="zdrowie_publiczne")
    row.update(changes)
    return row


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.mark.parametrize("changes,expected", [
    ({"czas_sekundy": ""}, []),
    ({"C1": "?", "wynik": "graniczne"}, []),
    ({"C1": "0", "wynik": "nie_spelnia"}, []),
    ({"C1": ""}, ["missing_or_invalid_C", "outcome_disagrees_with_ABC"]),
    ({"wynik": "nie_spelnia"}, ["outcome_disagrees_with_ABC"]),
    ({"domena": ""}, ["missing_or_invalid_domain"]),
    ({"czas_sekundy": "nan"}, ["invalid_duration"]),
])
def test_coding_validation_preserves_values_and_missing_time(changes, expected):
    row = label("a", **changes)
    before = copy.deepcopy(row)
    assert audit.coding_errors(row, {"zdrowie_publiczne"}) == expected
    assert row == before


def test_grouped_split_reaches_minimum_without_splitting_an_article():
    claims = [Claim(f"c{i}", f"https://example.org/{i // 3}", "falsz", "obalone",
                    "spelnia", "zdrowie_publiczne") for i in range(12)]
    before = copy.deepcopy(claims)
    dev, test, quotas = audit.proposed_split(claims, 4, 20260906)
    # Groups of 3: the smallest possible development set >=4 has 6 claims.
    assert len(dev) == len(test) == 6 and quotas == {"obalone": 4}
    assert not dev & test
    assert not {c.grupa for c in claims if c.id in dev} & {c.grupa for c in claims if c.id in test}
    assert (dev, test, quotas) == audit.proposed_split(claims[::-1], 4, 20260906)
    assert claims == before


@pytest.fixture
def synthetic_audit(tmp_path):
    config = yaml.safe_load(audit.CONFIG.read_text())
    source = [dict(url=f"https://demagog.org.pl/synthetic/{url}", claim_index=index,
                   claim=f"Syntetyczne twierdzenie {i}.", verdict="prawda" if positive else "falsz",
                   verdict_mapped="potwierdzone" if positive else "obalone", admission_route=["test"])
              for i, (url, index, positive) in enumerate([
                  ("a", 0, False), ("b", 0, True), ("b", 1, True), ("old", 0, False),
                  ("old", 1, False), ("reference", 0, True)])]
    ids = [claim_id(row) for row in source]
    records_path = tmp_path / "records.jsonl"
    records_path.write_text("".join(json.dumps(row)+"\n" for row in source))
    config["records"] = str(records_path)
    coding = [label(cid) for cid in ids[:4]] + [label(ids[5], C1="0", wynik="nie_spelnia")]
    config["parts"] = []
    for index, positions in enumerate(([0, 1], [2, 3, 5])):
        source_part = [source[i] for i in positions]
        rows = [coding[i if i < 4 else 4] for i in positions]
        part = {"name": f"part-{index}", "expected": len(rows)}
        part["coding"] = write_csv(tmp_path/f"coding-{index}.csv", rows)
        part["sample"] = write_csv(tmp_path/f"sample-{index}.csv",
            [{"id_twierdzenia": claim_id(row), "tekst_twierdzenia": row["claim"]} for row in source_part])
        part["key"] = write_csv(tmp_path/f"key-{index}.csv",
            [{"id_twierdzenia": claim_id(row), "url": row["url"], "claim_index": row["claim_index"]}
             for row in source_part])
        config["parts"].append(part)
    old = write_csv(tmp_path/"earlier.csv", [{"id_twierdzenia": ids[4]}])
    config["prior_samples"] = [old]
    config["prior_journal_globs"] = []
    config["ann_reconstruction"].update(sample=old, count=1, include_in_exclusions=False)
    config["proposal"].update(development_minimum=2)
    config["report"] = str(tmp_path/"report.json")
    config["outputs"] = {name: str(tmp_path/f"out-{name}.jsonl") for name in config["outputs"]}
    path = tmp_path/"audit.yaml"
    path.write_text(yaml.safe_dump(config))
    return config, path, ids


@pytest.mark.skip(reason="wymaga docs/decyzje.md, nieujętego w publicznej migawce")
def test_audit_routes_reference_and_excludes_prior_articles_across_resources(synthetic_audit):
    config, path, ids = synthetic_audit
    before = {p: audit.Path(p).read_bytes() for part in config["parts"]
              for p in (part["sample"], part["coding"], part["key"])}
    report, labels, records = audit.audit(config, path)
    # ID 3 is not the earlier ID 4, but their article is shared: quarantine it.
    assert report["quarantined"]["main"] == [ids[3]]
    assert report["exposure"][config["prior_samples"][0]]["direct_overlap_900"] == 0
    # The two true main claims also meet the old reference predicate. Keep both
    # in main; the C=0 claim alone is the disjoint reference resource.
    assert report["summaries"]["main_reference_overlap"]["claims"] == 2
    assert report["clean"]["reference"]["claims"] == 1
    assert report["proposal"]["article_overlap_development_test"] == 0
    assert report["proposal"]["overlap_earlier_articles"] == 0
    assert report["funnel"]["missing_times"] == 5
    assert all(audit.Path(p).read_bytes() == content for p, content in before.items())


@pytest.mark.skip(reason="wymaga docs/decyzje.md, nieujętego w publicznej migawce")
def test_final_export_is_guarded_and_detects_a_stale_review(synthetic_audit):
    config, path, ids = synthetic_audit
    report, labels, records = audit.audit(config, path)
    audit.Path(config["report"]).write_text(json.dumps(report))
    with pytest.raises(ValueError, match="explicit approval"):
        audit.export(config, report, labels, records)
    assert not any(audit.Path(p).exists() for p in config["outputs"].values())
    config["proposal"]["final_export_approved"] = True
    changed = copy.deepcopy(report)
    changed["inputs_sha256"][config["records"]] = "different"
    with pytest.raises(ValueError, match="changed since"):
        audit.export(config, changed, labels, records)
    audit.export(config, report, labels, records)
    h3 = [json.loads(line) for line in audit.Path(config["outputs"]["h3"]).read_text().splitlines()]
    assert {row["id_twierdzenia"] for row in h3} == set(report["proposal"]["ids"]["main_development"])
    assert all(set(row) == {"id_twierdzenia", "tekst_twierdzenia", "grupa", "domena"} for row in h3)


@pytest.mark.skip(reason="wymaga docs/decyzje.md, nieujętego w publicznej migawce")
def test_reference_claim_follows_its_main_articles_assignment(synthetic_audit):
    config, path, ids = synthetic_audit
    # Turn one of the two true claims from article b into an A+B, C=0
    # reference claim. This changes only a synthetic fixture, not any user CSV.
    coding_path = audit.Path(config["parts"][1]["coding"])
    fields, rows = audit.csv_rows(coding_path)
    rows[0].update(C1="0", wynik="nie_spelnia")
    write_csv(coding_path, rows, fields)
    report, _, _ = audit.audit(config, path)
    assert ids[1] in report["proposal"]["ids"]["main_development"]
    assert ids[2] in report["proposal"]["ids"]["reference_development"]
    assert ids[2] not in report["proposal"]["ids"]["reference_test"]
    assert report["proposal"]["article_overlap_development_test"] == 0


def test_coverage_mismatch_is_not_repaired_by_dropping_a_record(synthetic_audit):
    config, path, ids = synthetic_audit
    coding_path = audit.Path(config["parts"][0]["coding"])
    fields, rows = audit.csv_rows(coding_path)
    write_csv(coding_path, rows[1:], fields)
    original = coding_path.read_bytes()
    with pytest.raises(ValueError, match="ID coverage differs"):
        audit.audit(config, path)
    assert coding_path.read_bytes() == original


def test_repeat_is_blind_uses_full_frame_and_does_not_invent_elapsed_time(tmp_path):
    config = yaml.safe_load(audit.CONFIG.read_text())
    config["repeat"]["output"] = str(tmp_path/"blind.csv")
    config["repeat"]["minimum_24h_confirmed"] = False
    labels = {f"c{i:03}": label(f"c{i:03}", wynik="nie_spelnia") for i in range(900)}
    records = {cid: {"claim": f"Syntetyczne {cid}."} for cid in labels}
    report = {"inputs_sha256": {config["codebook"]: "0" * 64}, "parts": []}
    blocked = copy.deepcopy(config)
    blocked["repeat"]["status"] = "pending"
    with pytest.raises(ValueError, match="procedure"):
        audit.prepare_repeat(blocked, report, labels, records)
    audit.prepare_repeat(config, report, labels, records)
    fields, rows = audit.csv_rows(config["repeat"]["output"])
    assert fields == ["id_twierdzenia", "tekst_twierdzenia"]
    assert [r["id_twierdzenia"] for r in rows] == random.Random(config["repeat"]["seed"]).sample(sorted(labels), 30)
    manifest = json.loads(audit.Path(config["repeat"]["output"]).with_suffix(".manifest.json").read_text())
    assert manifest["minimum_24h_confirmed"] is False
    assert manifest["frame_count"] == 900 and "coding_condition" in manifest
    audit.prepare_repeat(config, report, labels, records)  # Same artifact, no second draw.
    with pytest.raises(FileExistsError):
        audit.write_new_files({config["repeat"]["output"]: b"replacement"})
