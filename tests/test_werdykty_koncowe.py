"""Hand-counted verdict denominators and evidence-only subgroup membership."""
import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.evaluation import werdykty_koncowe as report
from src.evaluation.statystyka import StatisticsConfig
from src.generation.config import load_config
from src.generation.prompts import PromptTemplate, build_prompt
from src.pipeline.dowody import POLA_PROMPTU


@pytest.fixture
def observations():
    # Three true: correct, wrong, abstention. Three false: correct, wrong, structural.
    # Correct=2/6; without structural=2/5; selective=2/4; abstention=1/6.
    # Balanced=(1/2 + 1/2)/2=1/2. False confirmation=1/3, refutation=1/3.
    # Group 0: both correct; group 1: both wrong; group 2: abstention+structural.
    values = ["potwierdzone", "obalone", "nierozstrzygnięte", "obalone", "potwierdzone", None]
    result = {}
    for i, verdict in enumerate(values):
        ref = "potwierdzone" if i < 3 else "obalone"
        cid = f"invented-{i}"
        result[cid] = {"id_twierdzenia": cid, "status": "ok" if verdict is not None else "structural_error",
                       "werdykt": verdict, "odniesienie": ref, "poprawny": verdict == ref,
                       "article_url": f"https://example.org/article/{i % 3}", "domain": "zdrowie_publiczne"}
    return result


@pytest.mark.parametrize("metric,numerator,denominator,value", [
    ("accuracy_all", 2, 6, 2/6), ("accuracy_without_structural", 2, 5, 2/5),
    ("selective_accuracy", 2, 4, .5), ("abstention_rate", 1, 6, 1/6),
    ("balanced_selective_accuracy", 1, 2, .5),
    ("false_confirmation_rate", 1, 3, 1/3), ("false_refutation_rate", 1, 3, 1/3),
])
def test_hand_counted_denominators(observations, metric, numerator, denominator, value):
    actual = report.point_counts(list(observations.values()), metric)
    assert (actual["numerator"], actual["denominator"]) == (numerator, denominator)
    assert actual["estimate"] == pytest.approx(value)
    if metric == "balanced_selective_accuracy":
        assert [(c["numerator"], c["denominator"]) for c in actual["components"]] == [(1, 2), (1, 2)]
        assert actual["n_claims_in_denominator"] == 4
    else:
        assert len(actual["denominator_claim_ids"]) == denominator


def test_bootstrap_keeps_whole_claims_and_whole_article_groups(observations):
    stats = StatisticsConfig(10000, .95, 42, .05)
    value = report.estimate(observations, "accuracy_all", stats)
    classical, grouped = (value["intervals"][v] for v in ("classical", "grouped"))
    # Classical count ~ Binomial(6,1/3): percentile bounds 0 and 4 successes / 6.
    # Grouped: three equiprobable groups with scores [1,0,0]. All-success draw
    # has probability (1/3)^3=1/27 > .025, hence the upper percentile is 1.
    assert (classical["ci_low"], classical["ci_high"]) == (0, 4/6)
    assert (grouped["ci_low"], grouped["ci_high"]) == (0, 1)
    assert classical["n_claims"] == grouped["n_claims"] == 6
    assert grouped["n_groups"] == 3
    assert all(len(members) == 2 for members in grouped["group_members"].values())
    assert all(v["n_resamples"] == 10000 and v["seed"] == 42 for v in (classical, grouped))
    assert report.estimate(observations, "accuracy_all", stats) == value


def test_undefined_replicates_and_empty_domain_remain_explicit(observations):
    stats = StatisticsConfig(10000, .95, 42, .05)
    value = report.estimate(observations, "selective_accuracy", stats)
    grouped = value["intervals"]["grouped"]
    assert grouped["status"] == "undefined_resamples"
    assert grouped["undefined_resamples"] > 0
    assert grouped["ci_low"] is grouped["ci_high"] is None
    empty = report.estimate({}, "accuracy_all", stats)
    assert empty["estimate"] is None and empty["numerator"] == empty["denominator"] == 0
    assert empty["intervals"]["classical"]["n_resamples"] == 0
    assert empty["intervals"]["classical"]["requested_resamples"] == 10000
    assert report.point_counts([observations['invented-0']], "balanced_selective_accuracy")["estimate"] is None


def evidence_row(primary_outside_prompt=False):
    candidates = []
    for i in range(20):
        fragment = {"id_fragmentu": f"f-{i}", "id_dokumentu": f"doc-{i}", "tekst": f"Invented evidence {i}",
                    "zrodlo": "gus" if primary_outside_prompt and i == 19 else "wikipedia",
                    "tytul": "Synthetic", "published_at": "2024-01-02", "date_kind": "publikacja",
                    "url": f"https://example.org/{i}"}
        candidates.append({"id_fragmentu": f"f-{i}", "fragment": fragment,
                           "ocena_kosinusowa": 1-i/100, "ocena_rerankera": float(20-i)})
    return {"pula": [c["fragment"] for c in candidates], "kandydaci": candidates,
            "wybrane": {"po_rerankingu": [f"f-{i}" for i in range(5)]}}


def test_wikipedia_five_and_twenty_are_separate_counts():
    mixed = evidence_row()
    mixed["pula"][0]["zrodlo"] = "mz"
    scope = report.wikipedia_scope({"all": evidence_row(), "lost": evidence_row(True), "mixed": mixed})
    assert scope["prompt_five_ids"] == ["all", "lost"]
    assert scope["pool_twenty_ids"] == ["all"]
    assert scope["primary_in_pool_but_not_prompt_ids"] == ["lost"]
    assert scope["counts"]["prompt_five"] == {"numerator": 2, "denominator": 3}
    assert scope["counts"]["pool_twenty"] == {"numerator": 1, "denominator": 3}
    assert scope["counts"]["primary_in_pool_but_not_prompt"] == {"numerator": 1, "denominator": 3}
    mixed["pula"][0]["zrodlo"] = "unknown"
    with pytest.raises(ValueError, match="Unknown evidence source"):
        report.wikipedia_scope({"invented": mixed})


@pytest.mark.parametrize("status,verdict,citations", [
    ("ok", "potwierdzone", [1]), ("ok", "nierozstrzygnięte", []), ("structural_error", None, None)])
def test_prompt_validation_keeps_abstentions_and_structural_errors(status, verdict, citations):
    ev = evidence_row(True)
    template = PromptTemplate.read(load_config('config/generation.yaml')["prompts"]["rag"])
    fragments = [{key: f[key] for key in POLA_PROMPTU} for f in ev["pula"][:5]]
    built = build_prompt("Invented claim", fragments, retrieval=True, template=template)
    row = {"status": status, "werdykt": verdict, "cytowania": citations, "twierdzenie": "Invented claim",
           "prompt": built.text, "prompt_sha256": template.sha256, "odwzorowanie_numerow": built.citation_map,
           "kandydaci": [{k: c[k] for k in ("id_fragmentu", "ocena_kosinusowa")} for c in ev["kandydaci"]],
           "wybrane": {"po_rerankingu": [{k: c[k] for k in ("id_fragmentu", "ocena_rerankera")} for c in ev["kandydaci"][:5]]}}
    view = SimpleNamespace(header={"config": {"retrieval": {"enabled": True}}, "prompts": {"rag": asdict(template)}},
                           records={"invented": row})
    report.validate_prompt(view, {"invented": ev})
    assert report.wikipedia_scope({"invented": ev})["prompt_five_ids"] == ["invented"]
    wrong = copy.deepcopy(ev)
    wrong["pula"][0]["tekst"] = "Other text"
    with pytest.raises(ValueError, match="Prompt differs"):
        report.validate_prompt(view, {"invented": wrong})


def test_discovery_uses_headers_excludes_h3_and_refuses_duplicates(tmp_path):
    plans = {"main": tmp_path/"main.jsonl", "reference": tmp_path/"reference.jsonl"}
    for i, (resource, name) in enumerate(__import__('itertools').product(plans, report.CONFIGURATIONS)):
        header = {"record_type": "run", "nazwa_konfiguracji": name,
                  "config": {"claims_file": str(plans[resource])}}
        (tmp_path/f"unrelated-name-{i}.jsonl").write_text(json.dumps(header)+'\n')
    # An H3 header is excluded before its body can be parsed as generator units.
    (tmp_path/'h3-bielik-001.jsonl').write_text(json.dumps({"record_type": "run", "purpose": "h3_latency"})+'\nNOT GENERATOR JSON\n')
    found, ignored = report.discover_runs(tmp_path, plans)
    assert len(found) == 8 and ignored[0]["reason"] == "h3_schema_excluded"
    duplicate = tmp_path/'duplicate.jsonl'
    duplicate.write_bytes(found['main', 'B-RAG'].read_bytes())
    with pytest.raises(ValueError, match="Multiple journals"):
        report.discover_runs(tmp_path, plans)
    duplicate.unlink()
    found['reference', 'G-LLM'].unlink()
    with pytest.raises(ValueError, match="Missing generator runs"):
        report.discover_runs(tmp_path, plans)


def test_identical_wikipedia_ids_for_all_configs_and_hand_paired_mcnemar(observations):
    resource = {"plan": {}, "runs": {}, "evidence_file": "synthetic"}
    for i in range(10):
        resource["plan"][f"c{i}"] = {"grupa": f"https://example.org/article/{i//2}",
            "domena": "zdrowie_publiczne", "werdykt_mapped": "obalone"}
    for name in report.CONFIGURATIONS:
        correct = {0, 1, 2, 3} if name == "B-RAG" else {0, 1, 2, 4, 5, 6, 7, 8}
        resource["runs"][name] = {"observations": {cid: {
            "id_twierdzenia": cid, "article_url": p["grupa"], "domain": p["domena"],
            "werdykt": "obalone" if i in correct else "potwierdzone", "odniesienie": "obalone",
            "status": "ok", "poprawny": i in correct} for i, (cid, p) in enumerate(resource["plan"].items())}}
    resource["wikipedia"] = report.wikipedia_scope({cid: evidence_row() for cid in resource["plan"]})
    resource["wikipedia"]["prompt_five_ids"] = ["c0", "c5", "c9"]
    result = report.build_report({"main": resource, "reference": copy.deepcopy(resource)}, StatisticsConfig(20, .95, 42, .05))
    for values in result["main"]["wikipedia_prompt_five"].values():
        metric = values["accuracy_all"]
        assert metric["denominator_claim_ids"] == ["c0", "c5", "c9"]
        assert metric["denominator"] == 3
    # A correct=4/10, B correct=8/10. Same-ID contingency [[3,1],[5,1]].
    # Six discordant pairs; exact two-sided p=2*(C(6,0)+C(6,1))/2**6=14/64=.21875.
    first = result["mcnemar"][0]
    assert first["table"] == ((3, 1), (5, 1)) and first["p_value"] == .21875
    assert first["a_correct"] == {"numerator": 4, "denominator": 10}
    assert first["b_correct"] == {"numerator": 8, "denominator": 10}
    assert first["difference"] == {"numerator": -4, "denominator": 10}
    assert len(result["mcnemar"]) == 6


def test_changed_inputs_prevent_publication(tmp_path):
    path = tmp_path/'input.jsonl'
    path.write_text('{}\n')
    inputs = report.InputFiles()
    inputs.add(path)
    path.write_text('{}\n{}\n')
    with pytest.raises(ValueError, match="Input changed"):
        inputs.verify_unchanged()
