"""Tests for the evaluation-set assembly (spec 3.3.1, 3.3.2). Run offline."""

import pytest

from src.evaluation.zbior import (
    Claim, Group, assert_disjoint, build_groups, proportions, reference_group,
    split_groups,
)


def claim(cid, url, verdict="obalone"):
    return Claim(id=cid, grupa=url, werdykt="falsz", werdykt_mapped=verdict,
                 wynik="spelnia", domena="zdrowie_publiczne")


def test_a_group_is_one_article():
    claims = [claim("a", "u1"), claim("b", "u1"), claim("c", "u2")]
    groups = build_groups(claims)
    assert [len(g.claims) for g in groups] == [2, 1]


def test_claims_from_one_article_never_land_on_both_sides():
    """The point of grouping: one article's claims share wording and sources."""
    claims = [claim(f"c{i}", f"u{i // 3}") for i in range(30)]
    development, test = split_groups(build_groups(claims), 0.7, seed=1)
    assert_disjoint(development, test)
    dev_ids = {c.id for g in development for c in g.claims}
    for group in build_groups(claims):
        ids = {c.id for c in group.claims}
        assert ids <= dev_ids or not (ids & dev_ids)


def test_the_disjointness_check_fails_when_a_group_is_on_both_sides():
    shared = Group(key="u1", claims=[claim("a", "u1")])
    with pytest.raises(AssertionError, match="po obu stronach"):
        assert_disjoint([shared], [shared])


def test_the_stratum_of_a_group_is_its_most_common_verdict():
    group = Group(key="u1", claims=[
        claim("a", "u1", "obalone"), claim("b", "u1", "obalone"),
        claim("c", "u1", "potwierdzone"),
    ])
    assert group.stratum == "obalone"


def test_reported_proportions_are_the_achieved_ones():
    claims = [claim(f"c{i}", f"u{i}", "obalone") for i in range(10)]
    development, test = split_groups(build_groups(claims), 0.7, seed=1)
    rows = proportions(development, test)
    achieved = rows["RAZEM"]["udzial_rozwojowej"]
    assert rows["RAZEM"]["rozwojowa"] + rows["RAZEM"]["testowa"] == 10
    # Zachlanny przydzial nie musi trafic w 0,7 co do kropki; raportujemy to,
    # co wyszlo, a nie to, co zalozono.
    assert 0.5 <= achieved <= 0.9


def test_reference_group_requires_a_and_b_but_not_c():
    """Its role is to check for false refutations of true information."""
    labels = {
        "t1": {"A": "tak", "B": "tak", "C1": "0", "C2": "0", "C3": "0", "C4": "0",
               "wynik": "nie_spelnia", "domena": "zdrowie_publiczne"},
        "t2": {"A": "graniczne", "B": "tak", "wynik": "graniczne", "domena": "zdrowie_publiczne"},
    }
    records = {
        "t1": {"url": "u1", "verdict": "prawda", "verdict_mapped": "potwierdzone", "claim": "x"},
        "t2": {"url": "u2", "verdict": "prawda", "verdict_mapped": "potwierdzone", "claim": "y"},
    }
    chosen = reference_group(labels, records)
    assert [c.id for c in chosen] == ["t1"]      # bez sygnalow C, ale A i B na tak


def test_reference_group_takes_only_confirmed_verdicts():
    labels = {"t1": {"A": "tak", "B": "tak", "wynik": "spelnia", "domena": "zdrowie_publiczne"}}
    records = {"t1": {"url": "u1", "verdict": "falsz", "verdict_mapped": "obalone", "claim": "x"}}
    assert reference_group(labels, records) == []
