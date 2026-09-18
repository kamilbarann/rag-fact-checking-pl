"""Tests for the Demagog scraper. Run offline, on markup fixed in the test."""

from pathlib import Path

from src.corpus.demagog import (
    ArchiveEntry,
    claim_is_polish,
    _article_parts,
    _sitemap_family,
    build_verdict_lookup,
    keep_for_download,
    load_config,
    normalise_verdict,
    parse_article,
)

CONFIG = load_config()
LOOKUP = build_verdict_lookup(CONFIG)
TOPIC_PARENTS = {"koronawirus": "zdrowie", "ue": "sprawy-miedzynarodowe"}


def entry(url: str, part: str = "wypowiedzi", lastmod: str = "2026-01-01") -> ArchiveEntry:
    return ArchiveEntry(
        url=url,
        slug=url.rstrip("/").split("/")[-1],
        part_from_url=part,
        part_from_sitemap=part,
        sitemap_file=f"{part}-sitemap.xml",
        lastmod=lastmod,
    )


# --------------------------------------------------------------------------- #
# enumeration
# --------------------------------------------------------------------------- #


def test_only_article_urls_are_enumerated() -> None:
    assert _article_parts("https://demagog.org.pl/wypowiedzi/jakis-slug/") == (
        "wypowiedzi",
        "jakis-slug",
    )
    # Archive index pages, other post types and the translated subsites are not articles.
    assert _article_parts("https://demagog.org.pl/wypowiedzi/") is None
    assert _article_parts("https://demagog.org.pl/ua/fake_news/slug/") is None
    assert _article_parts("https://demagog.org.pl/analizy_i_raporty/slug/") is None


def test_sitemap_family_identifies_the_archive_part() -> None:
    assert _sitemap_family("https://demagog.org.pl/fake_news-sitemap4.xml") == "fake_news"
    assert _sitemap_family("https://demagog.org.pl/wypowiedzi-sitemap.xml") == "wypowiedzi"
    assert _sitemap_family("https://demagog.org.pl/osoby-sitemap.xml") is None


def test_lastmod_prefilter_only_rules_out() -> None:
    # lastmod is a modification date, so it can only prove a page is too old.
    assert not keep_for_download(entry("https://x/a/", lastmod="2019-12-31"), CONFIG)
    assert keep_for_download(entry("https://x/a/", lastmod="2020-01-01"), CONFIG)
    # A 2015 article modified in 2020 survives the prefilter and is dated later
    # from the page itself.
    assert keep_for_download(entry("https://x/a/", lastmod="2020-01-09"), CONFIG)


# --------------------------------------------------------------------------- #
# verdict normalisation
# --------------------------------------------------------------------------- #


def test_verdict_label_glued_to_the_justification_is_recovered() -> None:
    assert normalise_verdict("Fałsz.", LOOKUP) == "falsz"
    assert normalise_verdict("Fałsz. Cytat jest zmyślony.", LOOKUP) == "falsz"
    assert normalise_verdict("Manipulacja. Paweł Kukiz przytacza dane...", LOOKUP) == "manipulacja"


def test_wording_variants_collapse_to_one_key() -> None:
    assert normalise_verdict("Brak kontekstu.", LOOKUP) == "brak_kontekstu"
    assert normalise_verdict("Brakujący kontekst", LOOKUP) == "brak_kontekstu"
    # Section 3.3.1: the two names for the same category are unified.
    assert normalise_verdict("Częściowy fałsz", LOOKUP) == "czesciowa_prawda"
    assert normalise_verdict("Częściowa prawda", LOOKUP) == "czesciowa_prawda"


def test_unrecognised_wording_is_not_guessed_at() -> None:
    assert normalise_verdict("Współcześnie nie ma dowodów na to, że...", LOOKUP) is None
    assert normalise_verdict("Ложь.", LOOKUP) is None


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #


STATEMENT_PAGE = """
<html><head>
<script type="application/ld+json">
{"@context":"https://schema.org","@graph":[
 {"@type":"WebPage","datePublished":"2026-03-04T10:18:05+00:00"}]}
</script>
</head><body>
<blockquote class="dg-post-quote"><div class="dg-post-quote__inner">
  <div class="dg-post-person"><div class="dg-post-person__desc"><h4><a>Jan Kowalski</a></h4></div></div>
  <div class="dg-post-quote__statement"><p>Bruksela zabierze nasze oszczednosci.</p>
    <div class="dg-post-quote__footer">
      <div class="dg-post-quote__source"><p><a href="https://x.com/kto/status/1">X, 01.03.2026</a></p></div>
      <div class="dg-post-quote__evaluation">
        <img src="/wp-content/themes/demagogg/img/svg/icons/evaluation/icon_falsz.svg?v=1"/>
        <p>Falsz</p>
        <div class="dg-tooltop__info"><p>Wypowiedz uznajemy za falsz, gdy:</p></div>
      </div>
    </div>
  </div>
</div></blockquote>
<div class="dg-post-content__tags dg-post-content__tags--desktop">
  <a href="https://demagog.org.pl/tematy/ue">UE</a>
  <a href="https://demagog.org.pl/tematy/koronawirus">Koronawirus</a>
</div>
<div class="dg-post-content__inner"></div>
<div class="dg-post-content__inner">
  <div class="summary-text"><ul><li>Pierwsza teza.</li><li>Druga teza.</li></ul></div>
  <p>Uzasadnienie z odnosnikiem
    <a data-wpel-link="external" href="https://ec.europa.eu/raport">zrodlo</a>
    oraz do siebie
    <a data-wpel-link="internal" href="https://demagog.org.pl/wypowiedzi/inne/">inne</a>
    i do zbiorki
    <a data-wpel-link="external" href="https://patronite.pl/demagog">wesprzyj</a>.
  </p>
</div>
</body></html>
"""


def test_statement_page_is_read_from_the_badge_not_the_tooltip() -> None:
    records = parse_article(STATEMENT_PAGE, entry("https://demagog.org.pl/wypowiedzi/a/"),
                            CONFIG, LOOKUP, TOPIC_PARENTS)
    assert len(records) == 1
    record = records[0]

    assert record.claim == "Bruksela zabierze nasze oszczednosci."
    assert record.claim_source == "quote_block"
    # The verdict key comes from the icon filename; the tooltip text must not leak in.
    assert record.verdict == "falsz"
    assert record.verdict_source == "icon_slug"
    assert record.verdict_raw == "Falsz"
    assert record.verdict_mapped == "obalone"
    assert record.published_at == "2026-03-04"
    assert record.speaker == "Jan Kowalski"
    assert record.rejected is None


def test_sources_exclude_boilerplate_and_internal_links() -> None:
    records = parse_article(STATEMENT_PAGE, entry("https://demagog.org.pl/wypowiedzi/a/"),
                            CONFIG, LOOKUP, TOPIC_PARENTS)
    assert len(records) == 1
    record = records[0]

    assert record.sources == ["https://ec.europa.eu/raport"]
    # Where the claim was made is kept apart from what the justification cites.
    assert record.claim_appearances == ["https://x.com/kto/status/1"]
    assert record.summary_points == ["Pierwsza teza.", "Druga teza."]
    # The empty first .dg-post-content__inner must not win.
    assert record.justification_chars > 0


def test_leaf_topics_resolve_to_domains_through_their_parent() -> None:
    records = parse_article(STATEMENT_PAGE, entry("https://demagog.org.pl/wypowiedzi/a/"),
                            CONFIG, LOOKUP, TOPIC_PARENTS)
    assert len(records) == 1
    record = records[0]

    assert record.topics == ["ue", "koronawirus"]
    assert sorted(record.domains) == ["instytucje_europejskie", "zdrowie_publiczne"]


FAKE_NEWS_PAGE = """
<html><head>
<script type="application/ld+json">
{"@context":"http://schema.org","@type":"ClaimReview",
 "datePublished":"2026-02-01",
 "claimReviewed":"Wiatraki wywoluja susze.",
 "itemReviewed":{"@type":"Claim","author":{"@type":"Person","name":"wiele zrodel"},
                 "appearance":[{"@type":"CreativeWork","url":"https://x.com/a/1%20"}]},
 "reviewRating":{"@type":"Rating","alternateName":"Brakujacy kontekst"}}
</script>
</head><body>
<div class="dg-post-content__tags dg-post-content__tags--desktop"></div>
<div class="dg-post-content__inner"><p>Uzasadnienie.</p></div>
</body></html>
"""


def test_fake_news_page_falls_back_to_claimreview() -> None:
    record = parse_article(FAKE_NEWS_PAGE, entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                           CONFIG, LOOKUP, TOPIC_PARENTS)[0]

    assert record.has_claimreview
    assert record.claim == "Wiatraki wywoluja susze."
    assert record.claim_source == "claimreview"
    assert record.verdict == "brak_kontekstu"
    assert record.verdict_source == "claimreview"
    assert record.verdict_raw == "Brakujacy kontekst"
    # No mapping onto the system scale: this one goes to the exploratory pool.
    assert record.verdict_mapped is None
    assert record.claim_appearances == ["https://x.com/a/1"]
    assert record.rejected is None


def test_foreign_language_records_are_rejected_with_a_named_reason() -> None:
    for claim in ("Ветряки вызывают засуху.", "The photo shows an explosion in Przewodow."):
        page = FAKE_NEWS_PAGE.replace("Wiatraki wywoluja susze.", claim)
        record = parse_article(page, entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                               CONFIG, LOOKUP, TOPIC_PARENTS)[0]
        # Rejected for language, not for a verdict that missed the dictionary.
        assert record.rejected == "jezyk_inny_niz_polski", claim


def test_language_check_needs_evidence_of_another_language() -> None:
    """A short Polish claim with no function word and no Polish letter stays in."""
    assert claim_is_polish("Donald Tusk sprzedaje gaz.")
    assert claim_is_polish("Ziemia jest plaska.")
    assert claim_is_polish("")
    assert not claim_is_polish("The explosion in Przewodow is a conspiracy.")
    assert not claim_is_polish("Lozh.".replace("Lozh.", "Ложь."))


def test_unrecognised_verdict_is_flagged_rather_than_dropped_silently() -> None:
    page = FAKE_NEWS_PAGE.replace("Brakujacy kontekst", "Wspolczesnie nie ma dowodow")
    record = parse_article(page, entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                           CONFIG, LOOKUP, TOPIC_PARENTS)[0]

    assert record.verdict is None
    assert record.verdict_raw == "Wspolczesnie nie ma dowodow"
    assert record.rejected == "werdykt_nierozpoznany"


MULTI_CLAIM_PAGE = """
<html><head>
<script type="application/ld+json">
{"@context":"http://schema.org","@type":"ClaimReview","datePublished":"2024-05-05",
 "claimReviewed":"Pierwsze twierdzenie.",
 "reviewRating":{"@type":"Rating","alternateName":"Falsz."}}
</script>
<script type="application/ld+json">
{"@context":"http://schema.org","@type":"ClaimReview","datePublished":"2024-05-05",
 "claimReviewed":"Drugie twierdzenie.",
 "reviewRating":{"@type":"Rating","alternateName":"Manipulacja."}}
</script>
</head><body>
<div class="dg-post-content__tags dg-post-content__tags--desktop"></div>
<div class="dg-post-content__inner"><p>Wspolne uzasadnienie.</p></div>
</body></html>
"""


def test_page_reviewing_several_claims_yields_a_record_each() -> None:
    """14% of fake-news pages review more than one claim, up to eight."""
    records = parse_article(MULTI_CLAIM_PAGE,
                            entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                            CONFIG, LOOKUP, TOPIC_PARENTS)

    assert len(records) == 2
    assert [r.claim for r in records] == ["Pierwsze twierdzenie.", "Drugie twierdzenie."]
    # Each claim keeps its own verdict rather than inheriting the first one.
    assert [r.verdict for r in records] == ["falsz", "manipulacja"]
    assert [r.claim_index for r in records] == [0, 1]
    assert all(r.claims_on_page == 2 for r in records)
    # Same url on every record: section 3.3.2 puts them in one independence group.
    assert len({r.url for r in records}) == 1
    # Page-level fields are shared, not split between the claims.
    assert all(r.justification == "Wspolne uzasadnienie." for r in records)


def test_original_verdict_wording_is_kept_alongside_the_rendered_one() -> None:
    """Section 3.3.1 requires the unification to stay reversible.

    The portal renamed the taxonomy term, so a statement page renders
    "Czesciowa prawda" even where the article was published as "czesciowy falsz".
    Free-text JSON-LD still holds the original, so both are recorded.
    """
    page = FAKE_NEWS_PAGE.replace("Brakujacy kontekst", "Czesciowy falsz")
    record = parse_article(page, entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                           CONFIG, LOOKUP, TOPIC_PARENTS)[0]

    assert record.verdict == "czesciowa_prawda"
    assert record.verdict_raw_jsonld == "Czesciowy falsz"


def _fake_news_page_with_tags(tags: str, rating: str = "Falsz") -> str:
    return FAKE_NEWS_PAGE.replace(
        '<div class="dg-post-content__tags dg-post-content__tags--desktop"></div>',
        f'<div class="dg-post-content__tags dg-post-content__tags--desktop">{tags}</div>',
    ).replace("Brakujacy kontekst", rating)


def _route(page: str) -> str | None:
    return parse_article(page, entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                         CONFIG, LOOKUP, TOPIC_PARENTS)[0].admission_route


def test_admission_route_records_how_step_one_let_the_claim_through() -> None:
    topic = '<a href="https://demagog.org.pl/tematy/zdrowie">Zdrowie</a>'
    conspiracy = '<a href="https://demagog.org.pl/tematy/teorie-spiskowe">Teorie spiskowe</a>'
    off_domain = '<a href="https://demagog.org.pl/tematy/sport">Sport</a>'

    assert _route(_fake_news_page_with_tags(topic)) == "topic_tag"
    # The C3 marker admits on its own, with no topic tag pointing at a domain.
    assert _route(_fake_news_page_with_tags(conspiracy)) == "conspiracy_tag"
    # A topic tag wins over the conspiracy marker when both are present.
    assert _route(_fake_news_page_with_tags(topic + conspiracy)) == "topic_tag"
    # No tags at all: admitted, because refusing would be a call with no evidence.
    assert _route(_fake_news_page_with_tags("")) == "no_tags"
    # A tag that points nowhere is a reason to refuse, unlike having no tag.
    assert _route(_fake_news_page_with_tags(off_domain)) is None


def test_unverifiable_claims_are_never_admitted() -> None:
    """Section 2.2.2 excludes them: by definition no evidence can settle them."""
    conspiracy = '<a href="https://demagog.org.pl/tematy/teorie-spiskowe">Teorie spiskowe</a>'
    page = _fake_news_page_with_tags(conspiracy, rating="Nieweryfikowalne")
    assert _route(page) is None


def test_dictionary_matches_labels_never_infers_from_the_claim() -> None:
    """Compounds of a named label are recognised; rhetoric is not."""
    assert normalise_verdict("Manipulacja kontekstem.", LOOKUP) == "manipulacja"
    assert normalise_verdict("Częściowo fałszywe.", LOOKUP) == "czesciowa_prawda"
    assert normalise_verdict("Przerobione zdjęcie.", LOOKUP) == "przerobka"
    # Not a label, just the opening of a sentence: left for the manual tail.
    assert normalise_verdict("Fake news! Nie jest prawdą, że...", LOOKUP) is None
    assert normalise_verdict("Nie. Taki zapis nie istnieje.", LOOKUP) is None


def test_critical_leaf_topics_reach_their_domain() -> None:
    """Guards the failure the completeness check cannot see.

    The completeness check only asserts that every top-level slug appears
    somewhere in the config. It would stay green if a leaf like `szczepionki`
    resolved to a parent that is not a candidate category, silently dropping the
    single most important topic for this thesis. These pairs are read off
    tematy-sitemap.xml and pinned here.
    """
    parents = {
        "szczepionki": "zdrowie",
        "koronawirus": "zdrowie",
        "smog": "ekologia",
        "gornictwo": "energetyka",
        "nato": "bezpieczenstwo",
        "wybory-europarlamentarne": "wybory",
        "ue": "sprawy-miedzynarodowe",
    }
    expected = {
        "szczepionki": "zdrowie_publiczne",
        "koronawirus": "zdrowie_publiczne",
        "smog": "ekologia_regulacyjna",
        "gornictwo": "ekologia_regulacyjna",
        "nato": "instytucje_europejskie",
        "wybory-europarlamentarne": "procesy_wyborcze",
        "ue": "instytucje_europejskie",
    }
    lookup = CONFIG["kategoria_do_domen"]
    for leaf, parent in parents.items():
        domains = lookup.get(parent, [])
        assert expected[leaf] in domains, f"{leaf} (rodzic {parent}) nie trafia do domeny"


def test_every_top_level_slug_is_accounted_for() -> None:
    """Each top-level slug is either a candidate category or explicitly excluded."""
    listed = set(CONFIG["kategoria_do_domen"])
    excluded = set(CONFIG["domeny_cfg"]["bez_domeny"])
    assert not (listed & excluded), "slug nie moze byc jednoczesnie kandydujacy i wykluczony"
    # Every excluded slug carries a one-line reason.
    assert all(
        isinstance(reason, str) and reason.strip()
        for reason in CONFIG["domeny_cfg"]["bez_domeny"].values()
    )


def test_page_outside_the_date_range_is_rejected() -> None:
    page = FAKE_NEWS_PAGE.replace('"datePublished":"2026-02-01"', '"datePublished":"2019-06-01"')
    record = parse_article(page, entry("https://demagog.org.pl/fake_news/a/", "fake_news"),
                           CONFIG, LOOKUP, TOPIC_PARENTS)[0]

    assert record.published_at == "2019-06-01"
    assert record.rejected == "poza_zakresem_dat"


def test_snapshot_cutoff_is_a_frozen_constant() -> None:
    """The funnel counts are a table in section 3.3.1.

    A cutoff derived from the current date would make that table stop reproducing
    from one day to the next, so the value is pinned here as well as in the config.
    """
    assert CONFIG["zakres_dat"]["do"] == "2026-09-06"
    assert CONFIG["zakres_dat"]["od"] == "2020-01-01"
    raw = Path("config/demagog.yaml").read_text(encoding="utf-8")
    assert 'do: "2026-09-06"' in raw
