import pytest

from src.evaluation.diagnostyka_archiwum import counted, date_cohorts, recover_metadata, verdict_metrics


def test_metadata_joins_by_url_not_source_claim_id_and_requires_agreement():
    url = "https://demagog.org.pl/fake_news/example/"
    plan = {"planned": {"grupa": url}}
    source = [(1, {"url": url, "id_twierdzenia": "different", "published_at": "2022-03-01", "part": "fake_news"}),
              (3, {"url": url, "id_twierdzenia": "another", "published_at": "2022-03-01", "part": "fake_news"})]
    metadata, coverage = recover_metadata(plan, source)
    assert metadata["planned"]["published_at"] == "2022-03-01"
    assert metadata["planned"]["archive_line_numbers"] == [1, 3]
    assert coverage["publication_date"]["numerator"] == 1
    assert coverage["url_fallback_count"] == 0
    source[1][1]["published_at"] = "2022-03-02"
    with pytest.raises(ValueError, match="Conflicting publication"):
        recover_metadata(plan, source)


def test_url_fallback_only_for_missing_part_and_no_imputed_date():
    url = "https://demagog.org.pl/wypowiedzi/example/"
    metadata, coverage = recover_metadata({"a": {"grupa": url}}, [(1, {"url": url})])
    assert metadata["a"]["archive_part"] == "wypowiedzi"
    assert metadata["a"]["published_at"] is None
    assert coverage["publication_date"]["missing_ids"] == ["a"]
    assert coverage["url_fallback_count"] == 1
    with pytest.raises(ValueError, match="contradicts URL"):
        recover_metadata({"a": {"grupa": url}}, [(1, {"url": url, "part": "fake_news"})])
    with pytest.raises(ValueError, match="No archive match"):
        recover_metadata({"a": {"grupa": url}}, [(1, {"url": url.rstrip("/")})])


def test_cohorts_balanced_by_dates_only_keep_same_day_together():
    metadata = {str(i): {"published_at": day} for i, day in enumerate([
        "2020-01-01", "2021-01-01", "2021-01-01", "2022-01-01", "2023-01-01"])}
    cohorts = date_cohorts(metadata)
    assert cohorts["earlier"]["ids"] == ["0", "1", "2"]
    assert cohorts["later"]["ids"] == ["3", "4"]
    unique = {str(i): {"published_at": f"202{i}-01-01"} for i in range(5)}
    assert date_cohorts(unique)["earlier"]["numerator"] == 2  # Equally balanced: earlier boundary.
    with pytest.raises(ValueError, match="identical publication"):
        date_cohorts({"a": {"published_at": "2020-01-01"}, "b": {"published_at": "2020-01-01"}})


@pytest.mark.parametrize("n,d,estimate", [(1, 9, None), (0, 0, None), (1, 10, .1)])
def test_small_denominator_counts_only(n, d, estimate):
    result = counted(n, d)
    assert (result["numerator"], result["denominator"], result["estimate"]) == (n, d, estimate)


def test_structural_and_abstention_in_overall_but_not_selective():
    observations = {}
    # 12 claims: 3 correct, 2 wrong, 4 abstentions, 3 structural errors.
    for i in range(12):
        verdict = "potwierdzone" if i < 5 else "nierozstrzygnięte" if i < 9 else None
        observations[str(i)] = {"id_twierdzenia": str(i), "article_url": f"https://example.com/{i}",
                                "status": "ok" if i < 9 else "structural_error", "werdykt": verdict,
                                "poprawny": i < 3, "odniesienie": "potwierdzone" if i < 3 else "obalone"}
    metrics = verdict_metrics(observations, observations)
    assert metrics["overall_accuracy"]["numerator"] == 3
    assert metrics["overall_accuracy"]["denominator"] == 12
    assert metrics["selective_accuracy"]["denominator"] == 5
    assert metrics["selective_accuracy"]["estimate"] is None
    assert metrics["abstention_rate"]["numerator"] == 4
    assert metrics["abstention_rate"]["denominator"] == 12
