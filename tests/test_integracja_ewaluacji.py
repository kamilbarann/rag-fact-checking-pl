"""Offline integration: real journals, shared evidence replay, judge and reports.

Only model replies and retrieval evidence are synthetic. No model, encoder,
reranker, Qdrant server, corpus or human qualification file is accessed.
"""
import json
from pathlib import Path

import pytest
import yaml

from src.evaluation import metryki, sedzia
from src.evaluation.dzienniki import read_journal
from src.evaluation.probki import claim_id
from src.evaluation.raporty import build_faithfulness_report, build_verdict_report, run_report
from src.evaluation.statystyka import StatisticsConfig
from src.evaluation.wejscia_sedziego import faithfulness_rows, hit_rows, load_reference_records
from src.generation.adapters import TransportError
from src.generation.config import load_config as generation_config
from src.pipeline.config import load_config as pipeline_config
from src.pipeline.dowody import EvidenceFile, EvidenceReplay, query_key, wybierz
from src.pipeline.run import Pipeline

from tests.test_dzienniki_ewaluacji import adapter, answer, producer  # noqa: F401 (pytest fixture)


STATS = StatisticsConfig(n_resamples=10_000, confidence_level=.95, seed=42, alpha=.05)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_real_journals_to_metrics_with_hand_counted_missing_and_resumed_claims(producer):
    process, path, run_id, schema, model = producer(
        answer(), answer("nierozstrzygnięte"), "invalid", "still invalid",
        TransportError("synthetic offline", retryable=True), answer(), answer())
    for cid in ("correct", "abstention", "structural", "transport"):
        process(cid, f"Syntetyczne {cid}.")
    references = {cid: "potwierdzone" for cid in
                  ("correct", "abstention", "structural", "transport", "missing")}
    groups = {cid: f"https://demagog.org.pl/synthetic/{index // 2}" for index, cid in enumerate(references)}
    before = path.read_bytes()
    view = read_journal(path, run_id, schema=schema)
    rows = metryki.verdict_rows(path, run_id, references, schema=schema)
    # Five planned: 1 correct + 1 abstention + 1 structural = 3 closed.
    # Transport + missing = 2 pending, not two extra structural errors.
    # Thus accuracy = 1/3, abstention = 1/3, structural errors = 1/3.
    assert len(rows) == 3
    assert metryki.overall_accuracy(rows) == pytest.approx(1 / 3)
    assert metryki.abstention_rate(rows) == pytest.approx(1 / 3)
    assert metryki.structural_error_rate(rows) == pytest.approx(1 / 3)
    abstention = [row for row in rows if row["id_twierdzenia"] == "abstention"]
    assert metryki.abstention_rate(abstention) == 1
    assert metryki.structural_error_rate(abstention) == 0
    # Both arms omit the SAME claim: equality of available IDs is insufficient.
    report = build_verdict_report({"B-RAG": view, "B-LLM": view}, references, groups, STATS)
    assert not report["complete"] and not report["comparisons"]
    item = report["configurations"]["B-RAG"]
    assert item["coverage"]["missing_ids"] == ["missing"]
    assert item["coverage"]["unclosed_ids"] == ["transport"]
    assert all(value["intervals"] is None for value in item["metrics"].values())
    assert path.read_bytes() == before  # Reporting does not repair/rewrite raw data.

    process("transport", "Syntetyczne transport.")
    process("missing", "Syntetyczne missing.")
    view = read_journal(path, run_id)
    report = build_verdict_report({"B-RAG": view, "B-LLM": view}, references, groups, STATS)
    # Resume contributes one outcome, not one observation per attempt:
    # 3 correct / 5 closed = .6; one abstention and one structural = .2 each.
    assert report["complete"]
    values = report["configurations"]["B-RAG"]["metrics"]
    assert values["poprawnosc ogolna"]["estimate"] == .6
    assert values["odsetek abstencji"]["estimate"] == .2
    assert values["odsetek bledow strukt."]["estimate"] == .2
    assert view.diagnostics["history_rows"] == 1
    assert model.send.call_count == 7
    pair = report["comparisons"][0]
    assert pair["mcnemar"]["table"] == ((3, 0), (0, 2))
    assert pair["mcnemar"]["p_value"] == 1
    interval = pair["metrics"]["poprawnosc ogolna"]
    assert interval["classical"]["claim_ids"] == tuple(sorted(references))
    assert interval["grouped"]["n_groups"] == 3
    assert interval["classical"]["ci_low"] == interval["grouped"]["ci_high"] == 0


@pytest.fixture
def recorded_experiment(tmp_path, monkeypatch):
    """Two synthetic claims, one article, a real Pipeline and EvidenceReplay."""
    records = [dict(url="https://demagog.org.pl/synthetic/article", claim_index=i,
                    claim=f"Twierdzenie syntetyczne {name}.", verdict="prawda" if i == 0 else "falsz",
                    verdict_mapped="potwierdzone" if i == 0 else "obalone",
                    justification=f"Referencyjne uzasadnienie {name}.") for i, name in enumerate("AB")]
    ids = [claim_id(row) for row in records]
    claims = [{"id_twierdzenia": cid, "tekst_twierdzenia": row["claim"]}
              for cid, row in zip(ids, records)]
    write_jsonl(tmp_path / "claims.jsonl", claims)
    # Reverse references to ensure all joins use permanent IDs, not row order.
    write_jsonl(tmp_path / "source.jsonl", records[::-1])
    pool = [{"id_fragmentu": f"chunk-{i}", "ocena_kosinusowa": 1 - i / 100,
             "ocena_rerankera": float(i),
             "fragment": {"id_fragmentu": f"chunk-{i}", "id_dokumentu": f"doc-{i}",
                          "tekst": f"Syntetyczny dowód {i}.", "zrodlo": "gus", "tytul": "Rocznik",
                          "published_at": "2024-03-01", "date_kind": "publikacja",
                          "url": f"https://corpus.example.org/doc-{i}"}} for i in range(20)]
    evidence_path = tmp_path / "evidence.jsonl"
    header = {"record_type": "evidence_run", "schema_version": 1, "id_dowodow": "synthetic-evidence",
              "pula_kandydatow": 20, "do_promptu": 5, "max_fragmentow_z_dokumentu": 2}
    evidence_rows = [{"record_type": "evidence", "schema_version": 1, "id_twierdzenia": cid,
                      "twierdzenie": row["claim"], "zapytanie_sha256": query_key(row["claim"]),
                      "kandydaci": pool,
                      "wybrane": {variant: [c["id_fragmentu"] for c in wybierz(pool, variant, 5, 2)]
                                  for variant in ("gesty", "gesty_reranking")},
                      "czasy_ms": {"kodowanie": 1., "wyszukiwanie": 2., "reranking": 3.}}
                     for cid, row in zip(ids, records)]
    write_jsonl(evidence_path, [header, *evidence_rows])
    configuration = sedzia.load_config()
    configuration.update(twierdzenia=str(tmp_path / "claims.jsonl"), rekordy=str(tmp_path / "source.jsonl"),
                         odstep_sekund=0, konfiguracje={})
    configuration["raporty"] = {name: str(tmp_path / name) for name in ("werdykty", "hit", "wiernosc")}
    for task, spec in configuration["zadania"].items():
        spec.update(dziennik=str(tmp_path / f"judge-{task}.jsonl"), id_przebiegu=f"synthetic-{task}")
        if task == "hit":
            spec["wejscie"] = str(evidence_path)

    pipelines = {}
    outputs = {}
    for name in ("B-RAG", "B-LLM", "G-RAG", "G-LLM"):
        retrieval = name.endswith("RAG")
        gconfig = generation_config("config/generation.yaml")
        gconfig["transport"]["max_attempts"] = 1
        gconfig["model_profile"] = "bielik" if name.startswith("B") else "openai"
        genpath = tmp_path / f"generation-{name}.yaml"
        genpath.write_text(yaml.safe_dump(gconfig))
        config = pipeline_config("config/pipeline.yaml")
        config.update(run_id=f"synthetic-{name}", configuration_name=name, generation_config=str(genpath),
                      claims_file=configuration["twierdzenia"], journal=str(tmp_path / f"{name}.jsonl"))
        config["retrieval"].update(enabled=retrieval, backend_id="synthetic-evidence",
            dowody=str(evidence_path) if retrieval else None,
            dowody_sha256=EvidenceFile(evidence_path).sha256() if retrieval else None,
            wariant="gesty_reranking" if retrieval else None)
        ppath = tmp_path / f"pipeline-{name}.yaml"
        ppath.write_text(yaml.safe_dump(config))
        citations = [1] if retrieval else []
        replies = [json.dumps({"werdykt": row["verdict_mapped"], "uzasadnienie": f"Uzasadnienie {name} {i}.",
                               "cytowania": citations}) for i, row in enumerate(records)]
        pipeline = Pipeline(config, adapter=adapter(*replies),
                            retrieve=EvidenceReplay(EvidenceFile(evidence_path)))
        outputs[name] = list(pipeline.run((cid, row["claim"]) for cid, row in zip(ids, records)))
        pipelines[name] = pipeline
        configuration["konfiguracje"][name] = dict(dziennik=config["journal"],
            id_przebiegu=config["run_id"], schemat="pipeline_v1", config=str(ppath), dowody=config["retrieval"]["dowody"])

    class OfflineJudge:
        calls = []

        def __init__(self, config):
            assert config["nazwa"] == "gemini-2.5-flash"

        def ask(self, prompt):
            self.calls.append(prompt)
            # Only the last chunk is relevant, and only to synthetic claim A.
            # Both claims use that same permanent chunk ID, with opposite ratings.
            import re
            if "Pole cytowania odpowiedzi systemu" in prompt:
                return json.dumps({"bez_tresci_nieuzrodlowionych": True,
                                   "cytowania_poprawne": True}), {"synthetic": True}
            numbers = re.findall(r"(?m)^\[(\d+)\]", prompt)
            return json.dumps({"oceny": [{"numer": int(n), "rownowazny":
                "Twierdzenie syntetyczne A." in prompt and "Syntetyczny dowód 19." in
                prompt.split(f"[{n}]\n", 1)[1].split("\n\n[", 1)[0]} for n in numbers]}), {"synthetic": True}

    monkeypatch.setattr(sedzia, "Model", OfflineJudge)
    # Replay/judging must remain usable without loading any retrieval module.
    import sys
    monkeypatch.setitem(sys.modules, "src.retrieval.wyszukiwanie", None)
    return configuration, ids, outputs, OfflineJudge


def test_real_pipeline_evidence_judge_and_three_reports(recorded_experiment):
    config, ids, outputs, judge = recorded_experiment
    reference = load_reference_records(config)
    rows = hit_rows(config["zadania"]["hit"]["wejscie"], reference)
    units = sedzia.hit_units(rows, 5)
    assert len(units) == 8 and all(len(unit["fragmenty"]) == 5 for unit in units)
    assert units[0]["werdykt_demagoga"] == "prawda"
    assert units[0]["uzasadnienie_demagoga"] == "Referencyjne uzasadnienie A."
    assert units[4]["werdykt_demagoga"] == "falsz"
    assert units[4]["uzasadnienie_demagoga"] == "Referencyjne uzasadnienie B."
    sedzia.run(config, "hit")
    spec = config["zadania"]["hit"]
    ratings = metryki.judged_fragments(Path(spec["dziennik"]), spec["id_przebiegu"])
    assert ratings[ids[0], "chunk-19"] is True
    assert ratings[ids[1], "chunk-19"] is False
    h2 = run_report(config, "hit")
    assert h2["complete"]
    # Dense selects 0..4, cross-encoder 19..15. Only (A,19) is relevant:
    # dense Hit@5 = 0/2; reranked Hit@5 = 1/2; pool Hit@20 = 1/2.
    # Paired rerank vs dense table [[0,1],[0,1]], p = 2*1/2 = 1.
    assert h2["variants"]["Hit@5 gesty"]["estimate"] == 0
    assert h2["variants"]["Hit@5 reranking"]["estimate"] == .5
    assert h2["variants"]["Hit@20 pula"]["estimate"] == .5
    assert h2["comparison"]["mcnemar"]["table"] == ((0, 1), (0, 1))
    assert h2["comparison"]["mcnemar"]["p_value"] == 1
    intervals = h2["comparison"]["intervals"]
    assert (intervals["classical"]["ci_low"], intervals["classical"]["ci_high"]) == (0, 1)
    # Both claims are from ONE Demagog article, not the 20 corpus documents.
    assert intervals["grouped"]["n_groups"] == 1
    assert (intervals["grouped"]["ci_low"], intervals["grouped"]["ci_high"]) == (.5, .5)

    for name in ("B-RAG", "G-RAG"):
        source = config["konfiguracje"][name]
        faithful = faithfulness_rows(source["dziennik"], source["id_przebiegu"], source["dowody"], reference, name)
        for item, generated in zip(faithful, outputs[name]):
            assert item["uzasadnienie"] == generated["uzasadnienie"]
            assert item["cytowania"] == generated["cytowania"] == [1]
            assert item["odwzorowanie_numerow"] == generated["odwzorowanie_numerow"]
            assert item["cytowane_id_fragmentow"] == ["chunk-19"]
            assert [fragment["id_fragmentu"] for fragment in item["fragmenty"]] == [f"chunk-{i}" for i in range(19, 14, -1)]
    sedzia.run(config, "wiernosc")
    assert len(judge.calls) == 12  # 8 H2 batches and 4 generated justifications.
    sedzia.run(config, "hit")
    sedzia.run(config, "wiernosc")
    assert len(judge.calls) == 12  # Resume reuses only fingerprint-validated units.
    faithful_report = run_report(config, "wiernosc")
    assert faithful_report["complete"]
    for item in faithful_report["configurations"].values():
        assert all(metric["estimate"] == 1 and metric["n_claims"] == 2 for metric in item["metrics"].values())
    assert all(item["intervals"]["grouped"]["estimate"] == 0 for item in faithful_report["comparisons"])
    h1 = run_report(config, "werdykty")
    assert h1["complete"] and len(h1["comparisons"]) == 6
    assert all(item["metrics"]["poprawnosc ogolna"]["estimate"] == 1 for item in h1["configurations"].values())
    assert sum(pair["role"] == "confirmatory" for pair in h1["comparisons"]) == 1
    for task in ("werdykty", "hit", "wiernosc"):
        path = Path(config["raporty"][task])
        saved = json.loads(path.with_suffix(".json").read_text())
        assert saved["complete"] and saved["provenance"]["inputs_sha256"][config["twierdzenia"]]
        assert "Klasyczny CI | Grupowy CI" in path.with_suffix(".md").read_text()


@pytest.mark.parametrize("mutation", ["evidence_text", "reference_text", "missing_evidence", "duplicate_reference",
                                      "wrong_generator", "judge_input", "judge_rating", "judge_schema", "judge_raw"])
def test_ambiguous_or_changed_input_is_blocked(recorded_experiment, mutation):
    config, ids, outputs, judge = recorded_experiment
    source = config["konfiguracje"]["B-RAG"]
    if mutation in {"evidence_text", "missing_evidence"}:
        path = Path(source["dowody"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if mutation == "evidence_text":
            rows[1]["kandydaci"][19]["fragment"]["tekst"] = "Zmieniony dowód."
        else:
            rows.pop()
        write_jsonl(path, rows)
    elif mutation in {"reference_text", "duplicate_reference"}:
        path = Path(config["rekordy"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if mutation == "reference_text":
            rows[0]["claim"] = "Inne twierdzenie."
        else:
            rows.append(rows[0])
        write_jsonl(path, rows)
    elif mutation == "wrong_generator":
        source["dziennik"] = config["konfiguracje"]["G-RAG"]["dziennik"]
        source["id_przebiegu"] = config["konfiguracje"]["G-RAG"]["id_przebiegu"]
    else:
        sedzia.run(config, "wiernosc")
        path = Path(config["zadania"]["wiernosc"]["dziennik"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if mutation == "judge_input":
            rows[0]["wejscie"]["cytowania"] = [2]
        elif mutation == "judge_rating":
            rows[0]["ocena"]["cytowania_poprawne"] = None
        elif mutation == "judge_raw":
            rows[0]["ocena"]["bez_tresci_nieuzrodlowionych"] = False
        else:
            rows[0].pop("schema_version")
        write_jsonl(path, rows)
    report = run_report(config, "wiernosc")
    assert not report["complete"] and report["blockers"]


def test_failed_and_missing_judgements_are_not_negative_hits(recorded_experiment):
    config, ids, outputs, judge = recorded_experiment
    sedzia.run(config, "hit", limit=2)
    path = Path(config["zadania"]["hit"]["dziennik"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].pop("ocena")
    rows[0]["blad"] = "synthetic transport failure"
    write_jsonl(path, rows)
    report = run_report(config, "hit")
    assert not report["complete"] and report["comparison"] is None
    assert len(report["judge_coverage"]["error_ids"]) == 1
    assert len(report["judge_coverage"]["missing_ids"]) == 6
    assert report["variants"]["Hit@20 pula"]["n_claims"] == 0
    assert all(item["intervals"] is None for item in report["variants"].values())


def test_actual_citations_determine_applicability():
    rating = {"bez_tresci_nieuzrodlowionych": True, "cytowania_poprawne": None}
    assert sedzia.faithfulness_result(rating, {"cytowania": []})
    assert sedzia.faithfulness_result(rating, {"cytowania": [1]}) is None
    rating["cytowania_poprawne"] = True
    assert sedzia.faithfulness_result(rating, {"cytowania": []}) is None
    assert sedzia.faithfulness_result(rating, {"cytowania": [1]})


def test_faithfulness_different_applicable_sets_are_not_silently_intersected():
    groups = {cid: "https://demagog.org.pl/synthetic/one" for cid in "ab"}
    coverage = {"complete": True, "status_ids": {"structural_error": []}}
    units = {"B-RAG": [{"id_twierdzenia": "a", "cytowania": [1]},
                       {"id_twierdzenia": "b", "cytowania": []}],
             "G-RAG": [{"id_twierdzenia": "a", "cytowania": [1]},
                       {"id_twierdzenia": "b", "cytowania": [1]}]}
    ratings = {name: {unit["id_twierdzenia"]: {"bez_tresci_nieuzrodlowionych": True,
                    "cytowania_poprawne": True if unit["cytowania"] else None} for unit in values}
               for name, values in units.items()}
    report = build_faithfulness_report(ratings, units, {name: coverage for name in units}, groups, STATS)
    assert report["complete"]
    grounding, citations = report["comparisons"]
    assert grounding["status"] == "complete" and grounding["intervals"]["grouped"]["n_claims"] == 2
    assert citations["status"] == "not_paired_different_or_empty_applicable_sets"
    assert citations["intervals"] is None and citations["only_b"] == ["b"]
    assert report["configurations"]["B-RAG"]["metrics"]["cytowania_poprawne"]["n_claims"] == 1
    assert report["configurations"]["G-RAG"]["metrics"]["cytowania_poprawne"]["n_claims"] == 2


def test_missing_generation_file_reports_every_planned_id(recorded_experiment):
    config, ids, outputs, judge = recorded_experiment
    Path(config["konfiguracje"]["B-LLM"]["dziennik"]).unlink()
    report = run_report(config, "werdykty")
    assert not report["complete"] and not report["comparisons"]
    missing = report["configurations"]["B-LLM"]["coverage"]
    assert missing["missing_ids"] == sorted(ids) and missing["closed_count"] == 0
    assert report["configurations"]["B-LLM"]["metrics"]["poprawnosc ogolna"]["estimate"] is None


def test_missing_plan_produces_a_blocker_report_without_model_calls(tmp_path, monkeypatch):
    config = sedzia.load_config()
    config["twierdzenia"] = str(tmp_path / "not-created.jsonl")
    config["raporty"]["werdykty"] = str(tmp_path / "blocked")
    def forbidden(*args, **kwargs):
        pytest.fail("No model belongs in offline reporting")
    monkeypatch.setattr(sedzia, "Model", forbidden)
    report = run_report(config, "werdykty")
    assert not report["complete"] and "not-created.jsonl" in report["blockers"][0]
    assert Path(config["raporty"]["werdykty"]).with_suffix(".json").exists()


def test_test_part_is_rejected_before_any_input_or_model_access(monkeypatch):
    # The shipped plan is frozen, so the gate is exercised on an unfrozen copy
    # built here. Reading the production value back would assert nothing.
    config = {**sedzia.load_config(Path("config/ewaluacja_testowa.yaml")),
              "konfiguracja_zamrozona": False}
    def forbidden(*args, **kwargs):
        pytest.fail("Test inputs must not be accessed before the freeze")
    monkeypatch.setattr(sedzia, "load_reference_records", forbidden)
    with pytest.raises(ValueError, match="before configuration freeze"):
        sedzia.run(config, "hit")
    with pytest.raises(SystemExit, match="przed zamrozeniem"):
        run_report(config, "werdykty")


@pytest.mark.parametrize("mutation", ["model", "text"])
def test_h1_rejects_changed_model_or_claim_even_if_ids_match(recorded_experiment, mutation):
    config, ids, outputs, judge = recorded_experiment
    path = Path(config["konfiguracje"]["B-RAG"]["dziennik"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "model":
        rows[1]["model"] = "another-model"
    else:
        rows[1]["twierdzenie"] = "Inne twierdzenie."
        rows[1]["generation_checkpoint"]["twierdzenie"] = rows[1]["twierdzenie"]
    write_jsonl(path, rows)
    report = run_report(config, "werdykty")
    assert not report["complete"] and report["blockers"]
