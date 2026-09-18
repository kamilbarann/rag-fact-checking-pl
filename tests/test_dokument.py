"""Tests for the shared corpus document contract (docs/format_dokumentu.md)."""

import pytest

from src.common.dokument import (
    ContractError,
    Document,
    content_hash,
    document_id,
    iso_day,
    normalise_text,
    validate,
)


def build(**overrides) -> Document:
    text = normalise_text("Treść dokumentu o szczepieniach.")
    source_key, version_key = "plwiki:1234", "99887766"
    fields = dict(
        id=document_id("wikipedia", source_key, version_key),
        url="https://pl.wikipedia.org/w/index.php?oldid=99887766",
        title="Szczepionka",
        published_at="2026-08-30",
        fetched_at="2026-09-06T18:41:04+02:00",
        source="wikipedia",
        domains=["zdrowie_publiczne"],
        source_type="wikitext",
        date_kind="publikacja",
        content_hash=content_hash(text),
        text=text,
        provenance={
            "run_id": "wikipedia-20260901",
            "source_key": source_key,
            "version_key": version_key,
            "publication_date": {
                "method": "revision_timestamp",
                "source_ref": "plwiki dump 20260901, page 1234, revision 99887766",
                "raw_value": "2026-08-30T11:22:33Z",
            },
        },
    )
    fields.update(overrides)
    return Document(**fields)


def test_a_complete_record_validates():
    assert validate(build()) is not None


# ---------- the mandatory publication date ----------


def test_an_empty_publication_date_is_refused():
    """Six GUS pages were excluded on this rule; it holds for every source."""
    with pytest.raises(ContractError, match="missing_published_at"):
        validate(build(published_at=""))


def test_a_publication_date_that_is_not_a_calendar_day_is_refused():
    with pytest.raises(ContractError, match="invalid_published_at"):
        validate(build(published_at="2026-08"))
    with pytest.raises(ContractError, match="kalendarzow"):
        validate(build(published_at="2026-02-30"))


def test_a_year_padded_to_the_first_of_january_is_refused():
    record = build(published_at="2026-01-01")
    record.provenance["publication_date"]["method"] = "rok"
    with pytest.raises(ContractError, match="01-01"):
        validate(record)


def test_a_genuine_first_of_january_is_allowed():
    assert validate(build(published_at="2026-01-01")) is not None


def test_a_naive_fetch_timestamp_is_refused():
    """Appending Z to a local time is exactly what the contract forbids."""
    with pytest.raises(ContractError, match="strefe"):
        validate(build(fetched_at="2026-09-06T18:41:04"))


# ---------- identity and integrity ----------


def test_the_identifier_follows_from_the_source_and_version_keys():
    """Hit@5 compares retrieved fragments against the sources Demagog cited,
    so an identifier that moved between runs would break that comparison."""
    with pytest.raises(ContractError, match="source_key"):
        validate(build(id="wikipedia:" + "0" * 64))


def test_the_identifier_survives_a_changed_extraction():
    """A fixed extractor over the same raw bytes keeps the id, not the hash."""
    first = build()
    second = build(text=normalise_text("Poprawiona treść."))
    second.content_hash = content_hash(second.text)
    assert first.id == second.id
    assert first.content_hash != second.content_hash
    assert validate(second) is not None


def test_a_checksum_of_something_other_than_the_text_is_refused():
    with pytest.raises(ContractError, match="content_hash"):
        validate(build(content_hash="0" * 64))


def test_unnormalised_text_is_refused():
    record = build(text="  Treść z obramowaniem.  ")
    record.content_hash = content_hash(record.text)
    with pytest.raises(ContractError, match="znormalizowany"):
        validate(record)


def test_normalisation_settles_line_endings_and_composition():
    assert normalise_text("a\r\nb\r\n") == "a\nb"
    assert normalise_text("szczepionká ") == normalise_text("szczepionká")


# ---------- domains ----------


def test_an_unknown_domain_is_refused():
    with pytest.raises(ContractError, match="nieznane domeny"):
        validate(build(domains=["gospodarka"]))


def test_domains_must_be_unique_and_sorted():
    with pytest.raises(ContractError, match="powtorzenia"):
        validate(build(domains=["zdrowie_publiczne", "zdrowie_publiczne"]))
    with pytest.raises(ContractError, match="posortowane"):
        validate(build(domains=["zdrowie_publiczne", "nadzor_finansowy"]))


def test_an_empty_domain_list_is_refused():
    with pytest.raises(ContractError, match="domains"):
        validate(build(domains=[]))


# ---------- provenance ----------


def test_provenance_must_say_where_the_date_came_from():
    record = build()
    del record.provenance["publication_date"]["source_ref"]
    with pytest.raises(ContractError, match="source_ref"):
        validate(record)


def test_an_unknown_field_is_refused_rather_than_carried():
    with pytest.raises(ContractError, match="nieznane pola"):
        validate({**build().to_json(), "domena_twierdzenia": "zdrowie_publiczne"})


def test_the_kind_of_date_must_be_stated():
    """An update date is informative, but must never pass as a publication date."""
    with pytest.raises(ContractError, match="date_kind"):
        validate(build(date_kind=""))
    with pytest.raises(ContractError, match="date_kind"):
        validate(build(date_kind="zgadywana"))
    assert validate(build(date_kind="aktualizacja")) is not None


def test_iso_day_reads_a_revision_timestamp():
    assert iso_day("2026-08-30T11:22:33Z") == "2026-08-30"
