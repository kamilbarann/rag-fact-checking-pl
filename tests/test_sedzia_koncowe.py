"""Offline arithmetic and denominator regressions, without model calls."""
import csv
from pathlib import Path

import pytest

from src.evaluation.sedzia_koncowe import (
    APPROVED_MISSING, acceptance_status, agreement, cap_changed,
    full_faithfulness, full_hit, hit_indicators, manual_csv, rate, recovery_flags,
)
from src.evaluation.statystyka import StatisticsConfig


STATS = StatisticsConfig(100, .95, 42, .05)


def groups(ids):
    return {cid: f"https://demagog.org.pl/{cid}/" for cid in ids}


def test_hand_calculated_kappa_and_margins():
    # Rows human no/yes, cols judge no/yes: [[8,2],[1,9]]. N=20.
    # Po=17/20=.85; Pe=(10*9+10*11)/400=.5.
    # Kappa=(.85-.5)/(1-.5)=.7=140/200; disagreements=2+1=3.
    outcomes = [(False, False)]*8 + [(False, True)]*2 + [(True, False)] + [(True, True)]*9
    pairs = {str(i): [(str(i), h, j)] for i, (h, j) in enumerate(outcomes)}
    result = agreement(pairs, groups(pairs), STATS)
    assert result["table"] == [[8, 2], [1, 9]]
    assert result["margins"] == {"human": {"no": 10, "yes": 10, "denominator": 20},
                                 "judge": {"no": 9, "yes": 11, "denominator": 20}}
    assert result["metrics"]["kappa"]["numerator"] == 140
    assert result["metrics"]["kappa"]["denominator"] == 200
    assert result["metrics"]["kappa"]["estimate"] == .7
    assert result["metrics"]["observed"]["estimate"] == .85
    assert len(result["disagreements"]) == 3
    assert acceptance_status(.7, .7) == "met"
    assert acceptance_status(.69, .7) == "not_met"


def test_undefined_kappa_is_not_failure_and_no_units_not_zero():
    result = agreement({"a": [("p", False, False)]}, groups(["a"]), STATS)
    assert result["metrics"]["observed"]["estimate"] == 1
    assert result["metrics"]["kappa"]["estimate"] is None
    assert acceptance_status(None, .7) == "undefined_not_a_failure"
    empty = agreement({}, {}, STATS)
    assert empty["metrics"]["kappa"]["estimate"] is None
    assert empty["metrics"]["observed"]["denominator"] == 0
    assert empty["metrics"]["observed"]["intervals"] is None
    assert rate({}, {}, STATS)["estimate"] is None


def test_pairs_stay_bundled_under_claim_and_article_bootstrap():
    pairs = {"a": [("a1", True, True), ("a2", False, True)],
             "b": [("b1", False, False), ("b2", True, False)]}
    result = agreement(pairs, {"a": "https://demagog.org.pl/shared/", "b": "https://demagog.org.pl/shared/"}, STATS)
    metric = result["metrics"]["observed"]
    assert (result["n_units"], result["n_claims"], result["n_groups"]) == (4, 2, 1)
    assert metric["intervals"]["classical"]["n_claims"] == 2
    assert metric["intervals"]["grouped"]["n_groups"] == 1
    assert metric["intervals"]["grouped"]["ci_low"] == .5
    assert metric["intervals"]["grouped"]["ci_high"] == .5


@pytest.mark.parametrize("bom", [True, False])
def test_manual_csv_utf8_and_nd(tmp_path, bom):
    path = tmp_path / "human.csv"
    path.write_text("id_jednostki,cytowania_poprawne_kamil\nżółć,nd\nb,tak\nc,nie\n",
                    encoding="utf-8-sig" if bom else "utf-8")
    rows = manual_csv(path, ["cytowania_poprawne_kamil"])
    assert rows == {"żółć": {"cytowania_poprawne_kamil": None},
                    "b": {"cytowania_poprawne_kamil": True},
                    "c": {"cytowania_poprawne_kamil": False}}


@pytest.mark.parametrize("content", [
    "id_jednostki,rownowazny_kamil\na,\n",
    "id_jednostki,rownowazny_kamil\na,nd\n",
    "id_jednostki,rownowazny_kamil\na,tak\na,nie\n",
    "id_jednostki,rownowazny_kamil\na,tak,extra\n",
    "id_jednostki,wrong\na,tak\n",
])
def test_manual_csv_rejects_malformed_without_defaults(tmp_path, content):
    path = tmp_path / "human.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        manual_csv(path, ["rownowazny_kamil"])


def test_ai_named_csv_not_opened(tmp_path):
    # Does not exist: refusal must precede reading it.
    with pytest.raises(ValueError, match="AI"):
        manual_csv(tmp_path / "ratings_AI.csv", ["rownowazny_kamil"])


def evidence_row(cid):
    return {"id_twierdzenia": cid, "pula": [{"id_fragmentu": f"f{i}"} for i in range(20)],
            "wybrane": {"przed_rerankingiem": [f"f{i}" for i in range(5)],
                        "po_rerankingu": [f"f{i}" for i in range(5, 10)]}}


def test_hit_or_on_claim_not_pair_fraction_and_exact_paired_table():
    # Two claims, forty pairs. Only a/f0 and b/f10 are equivalent.
    # Pool hit=2/2, dense=1/2, rerank=0/2; losses=1/2 and 2/2.
    # McNemar rows rerank yes/no, cols dense yes/no: [[0,0],[1,1]], p=1.
    rows = [evidence_row("a"), evidence_row("b")]
    ratings = {(cid, f"f{i}"): (cid, i) in {("a", 0), ("b", 10)} for cid in ("a", "b") for i in range(20)}
    report = full_hit(rows, ratings, groups(["a", "b"]), STATS)
    assert report["metrics"]["pool20"]["estimate"] == 1
    assert report["metrics"]["dense5"]["numerator"] == 1
    assert report["metrics"]["dense5"]["denominator"] == 2
    assert report["pool_hit_lost"]["dense5"]["estimate"] == .5
    assert report["pool_hit_lost"]["rerank5"]["estimate"] == 1
    assert report["mcnemar"]["table"] == ((0, 0), (1, 1))
    assert report["mcnemar"]["p_value"] == 1
    del ratings[("b", "f19")]
    with pytest.raises(KeyError):
        hit_indicators(rows, ratings)


def test_missing_judge_rating_not_false_and_nd_not_citation_denominator():
    rows = [
        {"id_jednostki": APPROVED_MISSING, "id_twierdzenia": "missing", "konfiguracja": "B-RAG",
         "blad": "format", "wejscie": {"cytowania": []}},
        {"id_jednostki": "B-RAG:a", "id_twierdzenia": "a", "konfiguracja": "B-RAG",
         "wejscie": {"cytowania": []}, "ocena": {"bez_tresci_nieuzrodlowionych": True, "cytowania_poprawne": None}},
        {"id_jednostki": "G-RAG:b", "id_twierdzenia": "b", "konfiguracja": "G-RAG",
         "wejscie": {"cytowania": [1]}, "ocena": {"bez_tresci_nieuzrodlowionych": False, "cytowania_poprawne": True}},
    ]
    out = full_faithfulness(rows, groups(["a", "b", "missing"]), STATS)
    b = out["B-RAG"]
    assert b["missing_share"] == {"numerator": 1, "denominator": 2}
    assert b["metrics"]["bez_tresci_nieuzrodlowionych"]["estimate"] == 1
    assert b["metrics"]["bez_tresci_nieuzrodlowionych"]["denominator"] == 1
    assert b["metrics"]["cytowania_poprawne"]["denominator"] == 0
    assert b["metrics"]["cytowania_poprawne"]["estimate"] is None
    assert out["G-RAG"]["metrics"]["cytowania_poprawne"]["denominator"] == 1
    rows[0]["id_jednostki"] = "another_missing"
    with pytest.raises(ValueError, match="authorization"):
        full_faithfulness(rows, groups(["a", "b"]), STATS)


@pytest.mark.parametrize("attempts,status,expected", [
    ([("structural_error", 0), ("ok", 1)], "ok", (True, True)),
    ([("transport_error", 0), ("ok", 0)], "ok", (False, False)),
    ([("structural_error", 0), ("transport_error", 1), ("ok", 1)], "ok", (True, True)),
    ([("structural_error", 0), ("structural_error", 1)], "structural_error", (True, False)),
    ([("ok", 0)], "ok", (False, False)),
])
def test_recovery_uses_format_repair_not_transport_retries(attempts, status, expected):
    row = {"status": status, "generation_checkpoint": {"status": status, "attempts": [
        {"status": s, "repair_round": r} for s, r in attempts]}}
    assert recovery_flags(row) == expected


def test_document_cap_compares_membership_preserves_ties():
    candidates = [{"id_fragmentu": str(i), "ocena_kosinusowa": 10-i, "ocena_rerankera": 10-i,
                   "fragment": {"id_dokumentu": "shared" if i < 3 else str(i)}} for i in range(7)]
    row = {"kandydaci": candidates, "wybrane": {"po_rerankingu": ["0", "1", "3", "4", "5"]}}
    assert cap_changed(row, "gesty_reranking")
    candidates[2]["fragment"]["id_dokumentu"] = "other"
    row["wybrane"]["po_rerankingu"] = ["0", "1", "2", "3", "4"]
    assert not cap_changed(row, "gesty_reranking")
