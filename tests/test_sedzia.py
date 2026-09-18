"""Tests for the judge (point 25): answer reading and unit construction."""

from src.evaluation.sedzia import (
    faithfulness_result,
    faithfulness_units,
    hit_result,
    hit_units,
    parse_json,
)


def unit(count=2):
    return {"fragmenty": [{"id_fragmentu": f"frg-{i}"} for i in range(1, count + 1)]}


def test_reads_a_fenced_object():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_ignores_text_around_the_object():
    assert parse_json('Oto ocena: {"a": 1} koniec.') == {"a": 1}


def test_braces_inside_a_string_do_not_close_the_object():
    assert parse_json('{"uwaga": "nawias } w tekscie", "a": 2}')["a"] == 2


def test_a_later_valid_object_does_not_rescue_a_broken_first_one():
    """Same rule as the generation parser: the first object is the answer."""
    assert parse_json('{"a": } {"a": 1}') is None


def test_ratings_are_mapped_onto_fragment_identifiers():
    answer = {"oceny": [{"numer": 1, "rownowazny": True, "uwaga": ""},
                        {"numer": 2, "rownowazny": False, "uwaga": ""}]}
    result = hit_result(answer, unit())
    assert result["frg-1"]["rownowazny"] is True
    assert result["frg-2"]["rownowazny"] is False


def test_a_missing_rating_invalidates_the_whole_batch():
    """Patching it would attach a judgement to the wrong fragment and leave no
    trace of having done so."""
    answer = {"oceny": [{"numer": 1, "rownowazny": True}]}
    assert hit_result(answer, unit()) is None


def test_a_number_outside_the_batch_invalidates_it():
    answer = {"oceny": [{"numer": 1, "rownowazny": True},
                        {"numer": 7, "rownowazny": True}]}
    assert hit_result(answer, unit()) is None


def test_a_non_boolean_rating_is_refused():
    answer = {"oceny": [{"numer": 1, "rownowazny": "tak"},
                        {"numer": 2, "rownowazny": False}]}
    assert hit_result(answer, unit()) is None


def test_each_pool_fragment_is_judged_exactly_once():
    """The same fragment appearing in both top-fives must not be judged twice:
    two judgements of one fragment could differ and the difference would be
    indistinguishable from the reranker's effect."""
    pool = [{"id_fragmentu": f"frg-{i}"} for i in range(6)] + [{"id_fragmentu": "frg-0"}]
    rows = [{"id_twierdzenia": "dmg-1", "tekst_twierdzenia": "t",
             "werdykt_demagoga": "falsz", "uzasadnienie_demagoga": "u", "pula": pool}]
    units = hit_units(rows, batch=5)
    judged = [f["id_fragmentu"] for u in units for f in u["fragmenty"]]
    assert sorted(judged) == sorted({f["id_fragmentu"] for f in pool})


def test_null_citations_are_kept_as_null_not_as_a_failure():
    answer = {"bez_tresci_nieuzrodlowionych": True, "cytowania_poprawne": None}
    result = faithfulness_result(answer, {})
    assert result["cytowania_poprawne"] is None


def test_a_structural_error_is_not_a_faithfulness_unit():
    """There is no justification to assess; it is counted in the verdict
    metrics instead."""
    rows = [{"id_twierdzenia": "dmg-1", "tekst_twierdzenia": "t",
             "werdykt": None, "uzasadnienie": "", "fragmenty": []}]
    assert faithfulness_units(rows, "B-RAG") == []
