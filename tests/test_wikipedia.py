"""Tests for the Wikipedia stage. Run offline, on wikitext fixed in the test."""

from collections import defaultdict

import yaml

from src.corpus.wikipedia import (
    Graph,
    admits,
    category_name,
    clean_wikitext,
    first_paragraph,
    fold,
    is_housekeeping,
    keyword_pattern,
    matches_keywords,
    normalise_title,
    page_categories,
    strip_links,
    strip_nested,
    walk,
)
from src.corpus.wikipedia_dump import load_config

CONFIG = load_config()
SEEDS = yaml.safe_load(open(CONFIG["plik_kategorii"], encoding="utf-8"))
PATTERNS = CONFIG["kategorie"]["porzadkowe_wzorce"]


# ---------- wikitext ----------


def test_nested_templates_are_removed_whole():
    text = "przed {{a|{{b|c}}|d}} po"
    assert strip_nested(text, "{{", "}}") == "przed  po"


def test_links_keep_their_display_text_and_drop_media():
    assert strip_links("[[SARS-CoV-2|wirus]] i [[grypa]]") == "wirus i grypa"
    assert strip_links("[[Plik:a.jpg|thumb|podpis]]tekst") == "tekst"
    assert strip_links("[[Kategoria:Choroby]]tekst") == "tekst"


def test_clean_keeps_headings_and_drops_bibliography():
    body, sections = clean_wikitext(
        "Wstęp.\n\n== Objawy ==\nGorączka.\n\n== Bibliografia ==\n* Książka\n",
        ["bibliografia"],
    )
    assert "Objawy" in body
    assert "Gorączka." in body
    assert "Książka" not in body
    assert [s["naglowek"] for s in sections] == [None, "Objawy"]


def test_clean_removes_refs_tables_and_comments():
    body, _ = clean_wikitext(
        "Zdanie<ref>przypis</ref> dalej.<!-- ukryte -->\n"
        "{| class=\"wikitable\"\n! Nagłówek\n|-\n| komórka\n|}\n",
        [],
    )
    assert body == "Zdanie dalej."


def test_first_paragraph_skips_short_leading_lines():
    body = "Krótka.\n\n" + "Właściwy akapit o chorobie zakaźnej. " * 3
    assert first_paragraph(body).startswith("Właściwy akapit")


def test_page_categories_reads_both_spellings_and_normalises():
    found = page_categories("[[Kategoria:choroby zakaźne|A]]\n[[Category:Epidemiologia]]")
    assert found == ["Choroby zakaźne", "Epidemiologia"]


# ---------- keywords ----------


def test_folding_makes_a_missing_diacritic_harmless():
    assert fold("Śmiertelność ŁÓDŹ") == "smiertelnosc lodz"
    pattern = keyword_pattern(["smiertelnosc"])
    assert matches_keywords("Zgony", "Śmiertelność w Polsce.", pattern)


def test_keywords_do_not_match_inside_a_longer_word():
    """`lek` sits inside `elektryczność`; a substring test would admit it."""
    pattern = keyword_pattern(["lek"])
    assert not matches_keywords("Elektryczność", "Zjawisko fizyczne.", pattern)
    assert matches_keywords("Lekarstwo", "Substancja lecznicza.", pattern)


def test_every_domain_has_seeds_within_the_range_the_spec_allows():
    """Section 3.2.1: from four to seven seed categories per domain."""
    for domain, spec in SEEDS["domeny"].items():
        assert 4 <= len(spec["kategorie_nasienne"]) <= 7, domain
        assert spec["slowa_kluczowe"], domain


def test_public_health_has_the_densest_coverage():
    """Two thirds of the evaluation set is public health, so it gets the most."""
    counts = {d: len(s["kategorie_nasienne"]) for d, s in SEEDS["domeny"].items()}
    assert counts["zdrowie_publiczne"] == max(counts.values())


def test_seed_lists_cover_exactly_the_seven_domains():
    assert set(SEEDS["domeny"]) == {
        "zdrowie_publiczne", "bezpieczenstwo_panstwa", "procesy_wyborcze",
        "nadzor_finansowy", "instytucje_europejskie", "ratownictwo_kryzysowe",
        "ekologia_regulacyjna",
    }


# ---------- category walk ----------


def test_housekeeping_categories_are_recognised_without_diacritics():
    assert is_housekeeping("Zmarli w 1990", PATTERNS)
    assert is_housekeeping("Szczepionki według producenta", PATTERNS)
    assert not is_housekeeping("Choroby zakaźne", PATTERNS)


def build(children: dict[str, list[str]], articles: dict[str, list[str]]) -> Graph:
    graph = Graph()
    graph.children = defaultdict(list, children)
    graph.articles = defaultdict(list, articles)
    graph.known = set(children) | {c for kids in children.values() for c in kids}
    return graph


def test_walk_stops_at_the_configured_depth():
    graph = build(
        {"A": ["B"], "B": ["C"], "C": ["D"], "D": []},
        {"A": ["a1"], "B": ["b1"], "C": ["c1"], "D": ["d1"]},
    )
    _, articles, _ = walk(graph, "A", 2, PATTERNS, 100, 100)
    assert articles == {"a1", "b1", "c1"}


def test_walk_terminates_on_a_cycle():
    """The category graph is not a tree; a plain recursion would not return."""
    graph = build({"A": ["B"], "B": ["A"]}, {"A": ["a1"], "B": ["b1"]})
    _, articles, _ = walk(graph, "A", 3, PATTERNS, 100, 100)
    assert articles == {"a1", "b1"}


def test_walk_skips_housekeeping_branches():
    graph = build(
        {"A": ["Zmarli w 1990", "B"], "B": [], "Zmarli w 1990": []},
        {"A": ["a1"], "B": ["b1"], "Zmarli w 1990": ["x1"]},
    )
    _, articles, _ = walk(graph, "A", 3, PATTERNS, 100, 100)
    assert articles == {"a1", "b1"}


def test_a_ceiling_that_fires_is_reported():
    graph = build({"A": ["B"], "B": []}, {"A": ["a1", "a2", "a3"], "B": ["b1"]})
    _, articles, warnings = walk(graph, "A", 3, PATTERNS, 100, 2)
    assert warnings and "sufit artykulow" in warnings[0]
    assert len(articles) >= 2


def test_normalise_title_matches_mediawiki_rules():
    assert normalise_title("choroby_zakaźne") == "Choroby zakaźne"
    assert normalise_title("COVID-19") == "COVID-19"


def test_category_pages_and_category_links_reduce_to_one_name():
    """A category page is titled "Kategoria:Ekologia"; links to it say "Ekologia".

    Left as they come out of the dump, every edge of the graph would point at a
    name no node carries, and the walk would return the seed and nothing else.
    """
    assert category_name("Kategoria:Ekologia") == "Ekologia"
    assert category_name("Category:Ekologia") == "Ekologia"
    assert category_name("Ekologia") == "Ekologia"


def test_graph_connects_a_category_page_to_its_parent():
    graph = Graph()
    for row in ({"tytul": "Kategoria:Szczepienia", "rodzice": ["Zdrowie publiczne"]},
                {"tytul": "Kategoria:Zdrowie publiczne", "rodzice": []}):
        name = category_name(row["tytul"])
        graph.known.add(name)
        for parent in row["rodzice"]:
            graph.children[category_name(parent)].append(name)
    graph.articles["Szczepienia"].append("Szczepionka")
    _, articles, _ = walk(graph, "Zdrowie publiczne", 3, PATTERNS, 100, 100)
    assert articles == {"Szczepionka"}


# ---------- keyword rule variants ----------


def test_the_three_readings_of_stage_two_are_not_nested():
    """Replacing the paragraph test loses articles as well as gaining them.

    An article whose lead names a keyword once passes the wording of section
    3.2.1 and fails a frequency threshold of two, so the wider reading is not
    a superset and `suma` is the only variant that cannot lose material.
    """
    pattern = keyword_pattern(["szczepion"])
    title, opening = "Kalendarz", "Szczepionka bywa w nim wspominana raz."
    body = opening

    assert admits(title, opening, body, pattern, "pierwszy_akapit", 2)
    assert not admits(title, opening, body, pattern, "caly_tekst", 2)
    assert admits(title, opening, body, pattern, "suma", 2)


def test_the_wider_reading_finds_a_keyword_below_the_lead():
    pattern = keyword_pattern(["szczepion"])
    opening = "Rzecz o czymś zupełnie innym."
    body = opening + "\n\nSzczepionka, szczepionkowy, szczepionki."

    assert not admits("Rzecz", opening, body, pattern, "pierwszy_akapit", 3)
    assert admits("Rzecz", opening, body, pattern, "caly_tekst", 3)


def test_the_threshold_keeps_one_stray_occurrence_out():
    pattern = keyword_pattern(["szczepion"])
    body = "Długi tekst o czymś innym. Szczepionka wspomniana raz."
    assert not admits("Tekst", "Długi tekst o czymś innym.", body, pattern, "caly_tekst", 3)


def test_an_unknown_reading_is_refused_rather_than_guessed():
    import pytest
    with pytest.raises(ValueError):
        admits("a", "b", "c", keyword_pattern(["x"]), "cokolwiek", 1)
