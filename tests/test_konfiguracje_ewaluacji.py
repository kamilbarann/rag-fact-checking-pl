"""Evaluation plans must name the journals the real pipeline will produce.

Only configuration loading and producer construction happen here. No research
claims, evidence files, models, index or test-set results are read or created.
"""

from pathlib import Path

import pytest
import yaml

from src.generation.config import load_config as load_generation_config
from src.pipeline.config import load_config as load_pipeline_config
from src.pipeline.run import Pipeline


ROOT = Path(__file__).resolve().parents[1]
PLANS = ("config/ewaluacja.yaml", "config/ewaluacja_testowa.yaml")
NAMES = ("B-RAG", "B-LLM", "G-RAG", "G-LLM")


def read_plan(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("plan_path", PLANS)
@pytest.mark.parametrize("name", NAMES)
def test_evaluation_identity_matches_real_pipeline_header(plan_path, name, tmp_path):
    """Catch stale generation-* IDs against actual pipeline run identity."""
    plan = read_plan(plan_path)
    spec = plan["konfiguracje"][name]
    pipeline_config = load_pipeline_config(ROOT / spec["config"])
    assert spec["schemat"] == "pipeline_v1"
    assert pipeline_config["run_id"] == spec["id_przebiegu"]
    assert pipeline_config["journal"] == spec["dziennik"]
    assert pipeline_config["claims_file"] == plan["twierdzenia"]
    assert pipeline_config["configuration_name"] == name
    assert pipeline_config["retrieval"]["dowody"] == spec["dowody"]

    generation = load_generation_config(ROOT / pipeline_config["generation_config"])
    assert generation["model_profile"] == ("bielik" if name.startswith("B-") else "openai")
    assert generation["retrieval"] is name.endswith("RAG")
    assert set(generation["prompts"].values()) == {
        "prompts/verdict_rag_v1.md", "prompts/verdict_no_retrieval_v1.md",
        "prompts/verdict_repair_v1.md",
    }
    if plan["czesc"] == "testowa":
        assert generation["run_id"] == pipeline_config["run_id"]
        assert generation["journal"] == pipeline_config["journal"]
    else:
        assert generation["run_id"] != pipeline_config["run_id"]
        assert generation["journal"] != pipeline_config["journal"]

    # Only the locations change for construction: no dataset or output file is
    # opened. The actual producer must override the generation identity.
    pipeline_config["journal"] = str(tmp_path / "unused-journal.jsonl")
    pipeline_config["claims_file"] = str(tmp_path / "unselected-claims.jsonl")
    producer = Pipeline(pipeline_config)
    header = producer.journal.header
    assert header["id_przebiegu"] == spec["id_przebiegu"]
    assert header["nazwa_konfiguracji"] == name
    assert header["generation_config"]["run_id"] == spec["id_przebiegu"]
    assert header["generation_config"]["journal"] == pipeline_config["journal"]
    assert not Path(pipeline_config["journal"]).exists()


@pytest.mark.parametrize("plan_path", PLANS)
def test_four_configurations_share_judging_and_only_rag_gets_evidence(plan_path):
    plan = read_plan(plan_path)
    assert set(plan["konfiguracje"]) == set(NAMES)
    assert plan["porownanie_glowne"] == ["B-RAG", "B-LLM"]
    assert plan["sedzia"]["dostawca"] == "google"
    assert plan["sedzia"]["nazwa"] == "gemini-2.5-flash"
    assert plan["sedzia"]["max_tokenow"] == 12000
    assert plan["sedzia"]["temperatura"] == 0
    assert plan["zadania"]["hit"]["fragmentow_na_wywolanie"] == 5
    assert plan["zadania"]["wiernosc"]["konfiguracje"] == ["B-RAG", "G-RAG"]
    evidence = plan["zadania"]["hit"]["wejscie"]
    for name, spec in plan["konfiguracje"].items():
        assert spec["dowody"] == (evidence if name.endswith("RAG") else None)
    assert plan["statystyka"] == "config/statystyka.yaml"
    assert set(plan["raporty"]) == {"werdykty", "hit", "wiernosc"}
    assert "odniesienie" not in plan


def test_development_and_test_have_separate_inputs_journals_and_reports():
    development, test = map(read_plan, PLANS)
    assert development["czesc"] == "rozwojowa"
    assert test["czesc"] == "testowa"
    # The flag has to be stated, not inherited from a missing key. Its production
    # value is a project decision and belongs to the test below, not here.
    assert isinstance(development["konfiguracja_zamrozona"], bool)
    assert isinstance(test["konfiguracja_zamrozona"], bool)
    assert development["twierdzenia"] != test["twierdzenia"]
    assert development["rekordy"] == test["rekordy"] == "data/corpus/demagog_records.jsonl"
    for key in ("dziennik", "id_przebiegu"):
        first = {spec[key] for spec in development["konfiguracje"].values()}
        second = {spec[key] for spec in test["konfiguracje"].values()}
        assert len(first) == len(second) == 4
        assert first.isdisjoint(second)
        for task in ("hit", "wiernosc"):
            assert development["zadania"][task][key] != test["zadania"][task][key]
    assert development["zadania"]["hit"]["wejscie"] != test["zadania"]["hit"]["wejscie"]
    assert set(development["raporty"].values()).isdisjoint(test["raporty"].values())


def test_coding_paths_match_coders_default_output_convention():
    """Do not create a parallel partial coding file when work is resumed."""
    inputs = (
        "kodowanie_reczne_500_czesc1", "kodowanie_reczne_500_czesc2",
        "kodowanie_reczne_400_czesc3",
    )
    expected = [f"data/pilot/kodowanie_{name}_p1.csv" for name in inputs]
    assert read_plan("config/zbior.yaml")["kodowanie"] == expected


def test_reference_resource_has_separate_pipeline_identities_and_no_judge():
    reference = read_plan('config/ewaluacja_odniesienia.yaml')
    main = read_plan('config/ewaluacja_testowa.yaml')
    development = read_plan('config/ewaluacja.yaml')
    assert reference['twierdzenia'] == 'data/eval/grupa_odniesienia.jsonl'
    assert reference['oczekiwane_twierdzenia'] == 52
    assert reference['czesc'] == 'testowa' and reference['zadania'] == {}
    assert set(reference['raporty']) == {'odniesienia'}
    used_runs = {item['id_przebiegu'] for plan in (main, development) for item in plan['konfiguracje'].values()}
    used_journals = {item['dziennik'] for plan in (main, development) for item in plan['konfiguracje'].values()}
    for name, spec in reference['konfiguracje'].items():
        pipeline = load_pipeline_config(ROOT/spec['config'])
        assert pipeline['claims_file'] == reference['twierdzenia']
        assert pipeline['run_id'] == spec['id_przebiegu'] and pipeline['run_id'] not in used_runs
        assert pipeline['journal'] == spec['dziennik'] and pipeline['journal'] not in used_journals
        assert pipeline['configuration_name'] == name
        generation = load_generation_config(ROOT/pipeline['generation_config'])
        assert generation['generation']['max_tokens'] == 512
        assert generation['generation']['temperature'] == 0
        assert pipeline['retrieval']['dowody'] == spec['dowody']
        assert spec['dowody'] == ('data/evidence/dowody-odniesienia-001.jsonl' if name.endswith('RAG') else None)
    validation = read_plan('config/walidacja_sedziego.yaml')
    assert validation['evaluation_config'] == 'config/ewaluacja_testowa.yaml'
    assert validation['expected_claims'] == 77
    assert validation['hit']['claims'] == 30 and validation['hit']['expected_pairs'] == 600
    assert validation['hit']['seed'] == 20260910
    assert validation['faithfulness']['configurations'] == {
        'B-RAG': {'responses': 15, 'seed': 20260911}, 'G-RAG': {'responses': 15, 'seed': 20260912}}


def test_an_unfrozen_test_plan_is_still_refused():
    """Builds the unfrozen plan here instead of asserting the production value.

    Freezing the configuration flipped the flag in `config/`, so reading it back
    no longer proves anything. What has to keep holding is the rule: a test-part
    plan that is not frozen must be refused, whatever the shipped files say.
    """
    from src.evaluation.metryki import guard_test_part

    development, test = map(read_plan, PLANS)
    guard_test_part({**development, "konfiguracja_zamrozona": False})
    guard_test_part({**test, "konfiguracja_zamrozona": True})
    for blocked in (False, None):
        with pytest.raises(SystemExit, match="zamrozeniem"):
            guard_test_part({**test, "konfiguracja_zamrozona": blocked})
    with pytest.raises(SystemExit, match="zamrozeniem"):
        guard_test_part({key: value for key, value in test.items()
                         if key != "konfiguracja_zamrozona"})
