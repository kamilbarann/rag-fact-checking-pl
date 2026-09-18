"""A decisive verdict under retrieval must cite a fragment.

Independent of the prompt version, unlike the `odnoszace_sie` rule of
prompts/verdict_rag_v2.md: the verdict prompt settled on v1, and this rule has to
bind whatever the prompt happens to say. It exists because a decisive verdict
with nothing cited was observed in the control run -- the Iran claim came back
`obalone` with an empty citation list under both v1 and v3 -- and because the
closed-world rule makes the supplied fragments the only admissible ground.

The no-retrieval variant is exempt by construction, not by concession: its prompt
supplies no numbered fragments and requires the list to stay empty, so applying
the rule there would reject every decisive verdict those configurations can
produce.
"""

import json

import pytest

from src.generation.responses import StructuralError, parse_response

ROZSTRZYGAJACE = ("potwierdzone", "obalone")


def answer(**fields):
    row = {"werdykt": "obalone", "uzasadnienie": "tekst", "cytowania": []}
    row.update(fields)
    return json.dumps(row, ensure_ascii=False)


@pytest.mark.parametrize("werdykt", ROZSTRZYGAJACE)
def test_decisive_verdict_without_citations_is_a_structural_error(werdykt):
    with pytest.raises(StructuralError, match="requires at least one citation"):
        parse_response(answer(werdykt=werdykt), fragment_count=5, retrieval=True)


@pytest.mark.parametrize("werdykt", ROZSTRZYGAJACE)
def test_one_citation_is_enough(werdykt):
    verdict = parse_response(answer(werdykt=werdykt, cytowania=[2]),
                             fragment_count=5, retrieval=True)
    assert verdict.werdykt == werdykt and verdict.cytowania == [2]


def test_abstention_may_still_cite_nothing():
    """Section 2.4 treats abstention as an outcome, not as a failed verdict."""
    verdict = parse_response(answer(werdykt="nierozstrzygnięte"),
                             fragment_count=5, retrieval=True)
    assert verdict.werdykt == "nierozstrzygnięte" and verdict.cytowania == []


@pytest.mark.parametrize("werdykt", ROZSTRZYGAJACE)
def test_the_rule_does_not_reach_configurations_without_retrieval(werdykt):
    verdict = parse_response(answer(werdykt=werdykt), fragment_count=0, retrieval=False)
    assert verdict.werdykt == werdykt and verdict.cytowania == []


def test_no_fragments_supplied_leaves_no_decisive_verdict_available():
    """Closed world with nothing in it: there is nothing a verdict could rest on.

    A consequence of the rule rather than a separate one. It cannot arise in the
    pipeline, which always supplies five, but it is the behaviour a caller gets.
    """
    with pytest.raises(StructuralError, match="requires at least one citation"):
        parse_response(answer(werdykt="obalone"), fragment_count=0, retrieval=True)
    parse_response(answer(werdykt="nierozstrzygnięte"), fragment_count=0, retrieval=True)


def test_the_prompt_specific_rule_is_reported_when_it_also_applies():
    """Both rules can fire at once; the more specific diagnosis is the useful one."""
    with pytest.raises(StructuralError, match="Empty odnoszace_sie"):
        parse_response(answer(werdykt="obalone", odnoszace_sie=[]),
                       fragment_count=5, retrieval=True)


def test_the_mode_must_be_stated():
    """No default: either value would be wrong for half the configurations."""
    with pytest.raises(TypeError):
        parse_response(answer(), fragment_count=5)
