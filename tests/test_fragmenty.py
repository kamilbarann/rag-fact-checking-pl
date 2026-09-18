"""Tests for the segmentation stage (spec 3.2.2). No model download needed."""

from src.corpus.fragmenty import (
    Fragment, fragment_id, header, merge_short_sections, split_sections,
)


def test_fragment_id_is_derived_from_the_document_and_position():
    doc = "wikipedia:" + "ab" * 32
    assert fragment_id(doc, 0) == "wikipedia-abababababab-0000"
    assert fragment_id(doc, 12) == "wikipedia-abababababab-0012"
    assert fragment_id(doc, 0) == fragment_id(doc, 0)


def test_header_carries_the_publication_date_of_the_document():
    """Section 3.2.1: the reader of a verdict must be able to tell how old
    the evidence is, so the date travels with every fragment."""
    fragment = Fragment(
        id_fragmentu="gus-0123456789ab-0003", id_dokumentu="gus:x", pozycja=3,
        tekst="...", tokenow=100, naglowek_sekcji="Wyniki",
        tytul="Ceny w gospodarce", url="https://stat.gov.pl/a",
        zrodlo="gus", published_at="2024-03-11", domeny=["nadzor_finansowy"],
    )
    text = header(fragment)
    assert "2024-03-11" in text
    assert "stat.gov.pl" in text
    assert "..." not in text          # naglowek nie zawiera tresci fragmentu


def test_sections_split_on_headings_not_on_sentences():
    body = "Wstęp zdaniowy o czymś.\n\nObjawy\n\nGorączka i kaszel są częste."
    sections = split_sections(body)
    assert [s[0] for s in sections] == [None, "Objawy"]


def test_a_document_without_headings_is_one_section():
    assert len(split_sections("Jedno zdanie o czymś istotnym.")) == 1


class FakeTokenizer:
    """Whitespace tokens: enough to exercise the merging rule without a model."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_a_short_section_is_folded_into_its_neighbour():
    """A dozen-token fragment scores high against anything, because it has no
    content to dilute its vector; reranking cannot repair that."""
    sections = [("Wstęp", "a " * 80), ("Cytat", "– zadeklarował minister.")]
    merged = merge_short_sections(sections, FakeTokenizer(), 64)
    assert len(merged) == 1
    assert "zadeklarował" in merged[0][1]
    assert "Cytat" in merged[0][1]          # naglowek scalonej sekcji nie ginie


def test_merging_continues_until_the_threshold_is_passed():
    """Two short sections still under the threshold keep absorbing the next."""
    sections = [("A", "x " * 10), ("B", "y " * 10), ("C", "z " * 200)]
    assert len(merge_short_sections(sections, FakeTokenizer(), 64)) == 1


def test_merging_stops_once_the_threshold_is_passed():
    sections = [("A", "x " * 10), ("B", "y " * 100), ("C", "z " * 200)]
    merged = merge_short_sections(sections, FakeTokenizer(), 64)
    assert len(merged) == 2                 # A i B razem, C juz osobno


def test_a_document_short_in_its_entirety_stays_one_fragment():
    merged = merge_short_sections([(None, "krótkie zdanie")], FakeTokenizer(), 64)
    assert len(merged) == 1


def test_header_names_the_kind_of_date():
    def make(kind):
        return Fragment(
            id_fragmentu="knf-a-0000", id_dokumentu="knf:x", pozycja=0, tekst="t",
            tokenow=1, naglowek_sekcji=None, tytul="Komunikat",
            url="https://www.knf.gov.pl/a", zrodlo="knf", published_at="2024-03-11",
            date_kind=kind, domeny=["nadzor_finansowy"],
        )
    assert "Data publikacji wersji" in header(make("publikacja"))
    assert "Data aktualizacji strony" in header(make("aktualizacja"))
