"""Tests for the structural rule added with prompts/verdict_rag_v2.md.

The rule exists because of a measured pattern, not a hunch: on the ten-claim
control run under v1, three of ten answers reached `obalone` from reasoning that
said only that the fragments did not confirm the claim. The evaluation set is
roughly four-fifths refuted, so a model reaching for `obalone` whenever evidence
is missing scores well for the wrong reason and looks like a working system.

Making the rule mechanical means the model has to name the fragments bearing on
the claim before it may decide, and an empty list admits abstention only.
"""

import json

import pytest

from src.generation.responses import StructuralError, parse_response


def answer(**fields):
    row = {"werdykt": "nierozstrzygnięte", "uzasadnienie": "tekst", "cytowania": []}
    row.update(fields)
    return json.dumps(row, ensure_ascii=False)


def test_v1_answers_still_parse_unchanged():
    """The field is optional: prompts that never asked for it are untouched."""
    verdict = parse_response(answer(werdykt="obalone", cytowania=[1]), fragment_count=5, retrieval=True)
    assert verdict.werdykt == "obalone"
    assert verdict.odnoszace_sie is None


def test_absent_is_not_the_same_as_empty():
    absent = parse_response(answer(), fragment_count=5, retrieval=True)
    empty = parse_response(answer(odnoszace_sie=[]), fragment_count=5, retrieval=True)
    assert absent.odnoszace_sie is None
    assert empty.odnoszace_sie == []


def test_an_empty_list_admits_only_abstention():
    parse_response(answer(odnoszace_sie=[]), fragment_count=5, retrieval=True)
    for verdict in ("obalone", "potwierdzone"):
        with pytest.raises(StructuralError, match="Empty odnoszace_sie"):
            parse_response(answer(odnoszace_sie=[], werdykt=verdict, cytowania=[]),
                           fragment_count=5, retrieval=True)


def test_citations_must_lie_inside_the_bearing_list():
    """A fragment cannot support the verdict without bearing on the claim."""
    parse_response(answer(odnoszace_sie=[1, 3], werdykt="obalone", cytowania=[3]),
                   fragment_count=5, retrieval=True)
    with pytest.raises(StructuralError, match="among the fragments"):
        parse_response(answer(odnoszace_sie=[1], werdykt="obalone", cytowania=[2]),
                       fragment_count=5, retrieval=True)


def test_bearing_numbers_must_reference_supplied_fragments():
    with pytest.raises(StructuralError, match="odnoszace_sie must reference"):
        parse_response(answer(odnoszace_sie=[7]), fragment_count=5, retrieval=True)
    with pytest.raises(StructuralError, match="odnoszace_sie must reference"):
        parse_response(answer(odnoszace_sie=[0]), fragment_count=5, retrieval=True)


def test_booleans_are_not_fragment_numbers():
    with pytest.raises(StructuralError, match="odnoszace_sie must reference"):
        parse_response(
            '{"odnoszace_sie": [true], "werdykt": "nierozstrzygnięte", '
            '"uzasadnienie": "t", "cytowania": []}', fragment_count=5, retrieval=True)


def test_an_unknown_extra_field_is_still_refused():
    with pytest.raises(StructuralError, match="Expected exactly"):
        parse_response(answer(pewnosc=0.9), fragment_count=5, retrieval=True)


def test_a_missing_required_field_is_still_refused():
    with pytest.raises(StructuralError, match="Expected exactly"):
        parse_response('{"odnoszace_sie": [], "werdykt": "nierozstrzygnięte"}',
                       fragment_count=5, retrieval=True)


def test_no_fragments_at_all_leaves_both_lists_empty():
    verdict = parse_response(answer(odnoszace_sie=[]), fragment_count=0, retrieval=True)
    assert verdict.odnoszace_sie == [] and verdict.cytowania == []
    with pytest.raises(StructuralError):
        parse_response(answer(odnoszace_sie=[1]), fragment_count=0, retrieval=True)
