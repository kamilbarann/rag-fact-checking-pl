"""Tests for detecting the contradictory coding state, A=tak with no domain."""

from src.evaluation.sprzeczne import contradictory


def row(**fields):
    base = {"id_twierdzenia": "dmg-1", "A": "tak", "domena": "zdrowie_publiczne",
            "B": "tak", "wynik": "spelnia"}
    base.update(fields)
    return base


def test_criterion_a_at_tak_without_a_domain_is_contradictory():
    assert contradictory([row(domena="brak_domeny")])


def test_an_empty_domain_counts_as_well():
    """The coder writes brak_domeny, but a hand-edited file can leave it blank
    and the state is the same assertion against itself."""
    assert contradictory([row(domena="")])


def test_a_domain_present_is_not_contradictory():
    assert contradictory([row()]) == []


def test_doubt_without_a_domain_is_left_alone():
    """A at graniczne means the coder has not settled whether a domain applies,
    so no domain is a coherent answer and nothing needs recoding."""
    assert contradictory([row(A="graniczne", domena="brak_domeny")]) == []


def test_rejection_without_a_domain_is_left_alone():
    assert contradictory([row(A="nie", domena="", B="", wynik="nie_spelnia")]) == []
