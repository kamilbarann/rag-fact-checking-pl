"""Synthetic inference checks, including independently hand-calculated answers."""

import json
import math
import random
from dataclasses import replace
from itertools import chain
from pathlib import Path
from statistics import mean, median

import pytest
import yaml

from src.evaluation import statystyka
from src.evaluation.statystyka import (
    bootstrap,
    load_config,
    mcnemar,
    paired_bootstrap,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "config/statystyka.yaml")


@pytest.fixture
def hand_pairs():
    #                           B correct   B incorrect
    # A correct                     3            1
    # A incorrect                   5            1
    # N = 10, b = 1, c = 5, b+c = 6. Under H0, X ~ Binomial(6, 1/2).
    # Exact two-sided p = 2 * P(X <= 1) = 2 * (C(6,0) + C(6,1)) / 2**6
    #                  = 2 * (1 + 6) / 64 = 14/64 = 0.21875.
    # Exact statistic = min(1,5) = 1 (NOT a chi-square statistic).
    # Accuracy A = 4/10, B = 8/10; A-B = -4/10 = -0.4.
    a = dict(zip("abcdefghij", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]))
    b = dict(zip("abcdefghij", [1, 1, 1, 0, 1, 1, 1, 1, 1, 0]))
    return a, b


def test_mcnemar_hand_calculated_small_table(config, hand_pairs):
    result = mcnemar(*hand_pairs, config=config)
    assert result.table == ((3, 1), (5, 1))
    assert result.n_claims == 10
    assert result.discordant_pairs == 6
    assert result.statistic == 1
    assert result.p_value == 0.21875
    assert result.accuracy_difference == -0.4
    assert result.method == "exact"
    assert result.alternative == "two-sided"
    assert result.reject_null is False


def test_equal_marginals_do_not_determine_mcnemar(config, hand_pairs):
    a, b = hand_pairs
    other_b = dict(zip("abcdefghij", [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]))
    assert sum(b.values()) == sum(other_b.values()) == 8
    original = mcnemar(a, b, config=config)
    rearranged = mcnemar(a, other_b, config=config)
    # Same marginals A=4/10 and B=8/10, but paired table [[4,0],[4,2]].
    # b=0, c=4: p = 2 * C(4,0) / 2**4 = 2/16 = 0.125, not 0.21875.
    assert rearranged.table == ((4, 0), (4, 2))
    assert rearranged.p_value == 0.125
    assert rearranged.p_value != original.p_value
    assert rearranged.accuracy_difference == original.accuracy_difference


def test_mcnemar_is_paired_by_id_and_symmetric(config, hand_pairs):
    a, b = hand_pairs
    forward = mcnemar(a, b, config=config)
    assert mcnemar(dict(reversed(list(a.items()))), b, config=config) == forward
    reverse = mcnemar(b, a, config=config)
    assert reverse.table == ((3, 5), (1, 1))
    assert reverse.p_value == forward.p_value
    assert reverse.accuracy_difference == -forward.accuracy_difference


def test_mcnemar_small_significant_table_and_no_discordance(config):
    a = {str(i): True for i in range(6)}
    b = {str(i): False for i in range(6)}
    # [[0,6],[0,0]]: p = 2 * C(6,0) / 2**6 = 2/64 = 0.03125 < 0.05.
    result = mcnemar(a, b, config=config)
    assert result.table == ((0, 6), (0, 0))
    assert result.p_value == 0.03125
    assert result.reject_null is True
    for outcomes in (a, b):
        same = mcnemar(outcomes, outcomes, config=config)
        assert same.discordant_pairs == 0
        assert same.statistic == 0
        assert same.p_value == 1
        assert same.reject_null is False


def test_mcnemar_balanced_discordance_caps_two_sided_probability(config):
    result = mcnemar({"a": 1, "b": 0}, {"a": 0, "b": 1}, config=config)
    assert result.table == ((0, 1), (1, 0))
    assert result.p_value == 1.0


def test_mcnemar_large_exact_tail_does_not_overflow(config):
    a = {str(i): 1 for i in range(1000)}
    b = {str(i): 0 for i in range(1000)}
    assert mcnemar(a, b, config=config).p_value == 2.0 ** -999


@pytest.mark.parametrize("invalid", [None, "1", "potwierdzone", 1.0, -1, 2, float("nan")])
def test_mcnemar_rejects_missing_and_nonbinary_outcomes(config, invalid):
    with pytest.raises(ValueError, match="correctness"):
        mcnemar({"claim": invalid}, {"claim": True}, config=config)


def test_bootstrap_percentiles_by_hand(config, monkeypatch):
    # Two whole claims, with values 0 and 10; sample size remains 2.
    # Preset 10000 draws: 250 means of 0, 9250 means of 5, 500 means of 10.
    # Linear 2.5th percentile: index 9999*.025 = 249.975 (zero-based),
    # 0 + .975*(5-0) = 4.875. 97.5th: 9999*.975 = 9749.025; both
    # neighbours equal 10. Percentile CI [4.875,10], basic CI [0,5.125].
    indices = iter(chain.from_iterable(
        [(0, 0)] * 250 + [(0, 1)] * 9250 + [(1, 1)] * 500
    ))

    class PresetRandom:
        def __init__(self, seed):
            assert seed == 42

        def randrange(self, stop):
            assert stop == 2
            return next(indices)

    monkeypatch.setattr(statystyka.random, "Random", PresetRandom)
    result = bootstrap({"a": 0, "b": 10}, mean, config=config)
    assert list(indices) == []
    assert result.estimate == 5
    assert result.ci_low == pytest.approx(4.875)
    assert result.ci_high == 10
    assert result.valid_resamples == 10000
    assert result.undefined_resamples == 0
    assert result.status == "ok"


def test_bootstrap_is_reproducible_and_independent_of_mapping_order(config):
    claims = {"a": 1, "b": 3, "c": 7, "d": 11}
    global_rng_state = random.getstate()
    first = bootstrap(claims, mean, config=config)
    second = bootstrap(dict(reversed(list(claims.items()))), mean, config=config)
    assert first == second
    assert random.getstate() == global_rng_state
    assert first.n_claims == 4
    assert first.claim_ids == ("a", "b", "c", "d")
    assert first.estimate == 5.5
    assert first.ci_low < first.estimate < first.ci_high


def test_bootstrap_samples_whole_claims_with_replacement(config):
    # H3 repetitions remain together: one value is the entire group of timings.
    groups = {"a": (1, 2, 3, 4, 5), "b": (11, 12, 13, 14, 15)}
    calls = 0
    repeated_group_seen = False

    def timing_median(sample):
        nonlocal calls, repeated_group_seen
        calls += 1
        assert len(sample) == 2
        assert all(group is groups["a"] or group is groups["b"] for group in sample)
        repeated_group_seen |= sample[0] is sample[1]
        return median([timing for group in sample for timing in group])

    result = bootstrap(groups, timing_median, config=config)
    assert calls == 10001  # The original estimate and exactly 10000 resamples.
    assert repeated_group_seen
    assert result.n_claims == 2  # Not ten independent timing measurements.
    assert result.estimate == 8
    # The only possible sample medians are 3, 8, 13 (probabilities 1/4,1/2,1/4).
    assert (result.ci_low, result.ci_high) == (3, 13)


def test_paired_bootstrap_preserves_correspondence_and_difference_sign(config):
    a = {"first": 1, "second": 4, "third": 16, "fourth": 64}
    b = {key: value - 7 for key, value in reversed(list(a.items()))}
    result = paired_bootstrap(a, b, mean, config=config)
    # Every matched claim differs by exactly 7. Independent resampling would
    # invent uncertainty even though all possible paired bootstrap means are 7.
    assert result.estimate == 7
    assert (result.ci_low, result.ci_high) == (7, 7)
    assert result.paired is True
    assert result.contrast == "A - B"
    reverse = paired_bootstrap(b, a, mean, config=config)
    assert reverse.estimate == -7
    assert (reverse.ci_low, reverse.ci_high) == (-7, -7)


def test_paired_bootstrap_recomputes_nonlinear_metric_on_each_whole_sample(config):
    # For size-two samples the maximum is nonlinear: max(A)-max(B) must
    # not be replaced with max(A-B): max([10,1])-max([0,8])=2,
    # whereas max([10,-7])=10.
    result = paired_bootstrap({"a": 10, "b": 1}, {"a": 0, "b": 8}, max, config=config)
    assert result.estimate == 2
    # Paired draws AA, AB/BA, BB give differences 10, 2, -7 respectively.
    assert (result.ci_low, result.ci_high) == (-7, 10)


def test_single_claim_and_constant_statistics(config):
    single = bootstrap({"only": 17}, mean, config=config)
    assert single.estimate == single.ci_low == single.ci_high == 17
    equal = paired_bootstrap({"only": 17}, {"only": 17}, mean, config=config)
    assert equal.estimate == equal.ci_low == equal.ci_high == 0


@pytest.mark.parametrize("function", [mcnemar, paired_bootstrap])
def test_paired_inference_rejects_mismatched_claim_sets(config, function):
    args = (mean,) if function is paired_bootstrap else ()
    with pytest.raises(ValueError, match="missing in A: \\['c'\\].*missing in B: \\['b'\\]"):
        function({"a": 1, "b": 0}, {"a": 1, "c": 0}, *args, config=config)


@pytest.mark.parametrize("claims", [{}, [], {1: 0}, {"": 0}, {" ": 0}])
def test_bootstrap_rejects_invalid_claim_mapping(config, claims):
    with pytest.raises(ValueError):
        bootstrap(claims, mean, config=config)


def test_undefined_replicates_are_reported_without_conditional_interval(config):
    def selective_statistic(sample):
        decided = [value for value in sample if value is not None]
        return mean(decided) if decided else None

    result = bootstrap({"a": 1, "b": None}, selective_statistic, config=config)
    assert result.estimate == 1
    assert result.status == "undefined_resamples"
    assert result.ci_low is result.ci_high is None
    assert 0 < result.undefined_resamples < 10000
    assert result.valid_resamples + result.undefined_resamples == 10000
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("missing", [None, math.nan, math.inf, -math.inf])
def test_undefined_original_statistic_has_no_interval(config, missing):
    result = bootstrap({"a": 1}, lambda _: missing, config=config)
    assert result.status == "undefined_estimate"
    assert result.estimate is result.ci_low is result.ci_high is None
    assert result.undefined_resamples == 10000
    json.dumps(result.to_dict(), allow_nan=False)


def test_paired_bootstrap_reports_undefined_on_either_side(config):
    for a, b in (({"a": None}, {"a": 1}), ({"a": 1}, {"a": None})):
        result = paired_bootstrap(a, b, lambda values: values[0], config=config)
        assert result.status == "undefined_estimate"
        assert result.undefined_resamples == 10000


def test_callback_errors_are_not_treated_as_sampling_uncertainty(config):
    def broken_statistic(_):
        raise ZeroDivisionError("metric implementation bug")

    with pytest.raises(ZeroDivisionError, match="implementation bug"):
        bootstrap({"a": 1}, broken_statistic, config=config)
    for invalid in (True, "1", [1]):
        with pytest.raises(TypeError, match="real scalar"):
            bootstrap({"a": 1}, lambda _: invalid, config=config)


def test_config_is_versioned_and_results_are_json_safe(config, hand_pairs):
    assert config.n_resamples == 10000
    assert config.confidence_level == 0.95
    assert config.seed == 42
    assert config.alpha == 0.05
    result = bootstrap({"a": 1}, mean, config=config).to_dict()
    assert result["resampling_unit"] == "claim"
    assert result["method"] == "percentile"
    assert result["quantile_method"] == "linear"
    assert result["seed"] == 42
    assert result["python_version"]
    json.dumps(result, allow_nan=False)
    json.dumps(mcnemar(*hand_pairs, config=config).to_dict(), allow_nan=False)


@pytest.mark.parametrize("field,value", [
    ("n_resamples", 0), ("n_resamples", True), ("n_resamples", 1.5),
    ("seed", -1), ("seed", True), ("seed", 1.5),
    ("confidence_level", 0), ("confidence_level", 1),
    ("confidence_level", math.nan), ("alpha", math.inf), ("alpha", True),
])
def test_invalid_numeric_config_is_rejected(config, field, value):
    with pytest.raises(ValueError):
        replace(config, **{field: value})


@pytest.mark.parametrize("section,key,value", [
    ("bootstrap", "method", "BCa"),
    ("bootstrap", "quantile_method", "nearest"),
    ("mcnemar", "method", "asymptotic"),
    ("mcnemar", "alternative", "greater"),
    ("bootstrap", "typo", 1),
])
def test_config_rejects_unsupported_methods_and_unknown_keys(tmp_path, section, key, value):
    data = yaml.safe_load((ROOT / "config/statystyka.yaml").read_text())
    data[section][key] = value
    path = tmp_path / "stats.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_config(path)


def test_grouped_bootstrap_keeps_entire_articles_and_multiplicities(config):
    claims = {"a": 0, "b": 0, "c": 0, "d": 10}
    groups = {"a": "https://demagog.org.pl/a/", "b": "https://demagog.org.pl/a/",
              "c": "https://demagog.org.pl/a/", "d": "https://demagog.org.pl/b/"}
    sizes = set()

    def statistic(sample):
        sizes.add(len(sample))
        assert sample.count(0) in (0, 3, 6)
        assert sample.count(10) in (0, 1, 2)
        return mean(sample)

    result = bootstrap(claims, statistic, config=config, groups=groups)
    # Two sampled groups: AA gives six zeros, AB/BA three zeros and one ten,
    # BB two tens. Original mean=10/4=2.5, NOT mean([mean(A),mean(B)])=5.
    assert sizes == {2, 4, 6}
    assert result.estimate == 2.5
    assert (result.ci_low, result.ci_high) == (0, 10)
    assert result.n_claims == 4
    assert result.n_groups == 2
    assert result.resampling_unit == "article_url"
    assert result.group_members["https://demagog.org.pl/a/"] == ("a", "b", "c")


def test_both_intervals_are_reported_and_grouped_interval_can_be_wider(config):
    claims = {f"a{i}": 0 for i in range(10)} | {f"b{i}": 1 for i in range(10)}
    groups = {key: f"https://demagog.org.pl/{key[0]}/" for key in claims}
    report = statystyka.bootstrap_report(claims, mean, groups=groups, config=config)
    assert report.classical.estimate == report.grouped.estimate == 0.5
    assert report.classical.ci_low > 0
    assert report.classical.ci_high < 1
    assert (report.grouped.ci_low, report.grouped.ci_high) == (0, 1)
    assert set(report.to_dict()) == {"classical", "grouped"}
    assert "Klasyczny CI 95% | Grupowy CI 95%" in report.markdown("trafność")
    json.dumps(report.to_dict(), allow_nan=False)


def test_paired_grouped_bootstrap_uses_same_articles_in_both_configurations(config):
    a = {"a": 2, "b": 9, "c": 100}
    b = {key: value - 7 for key, value in reversed(list(a.items()))}
    groups = {"a": "https://demagog.org.pl/a/", "b": "https://demagog.org.pl/a/",
              "c": "https://demagog.org.pl/b/"}
    report = statystyka.bootstrap_report(a, mean, b=b, groups=groups, config=config)
    assert report.classical.paired and report.grouped.paired
    assert report.grouped.estimate == 7
    assert report.grouped.ci_low == pytest.approx(7)
    assert report.grouped.ci_high == pytest.approx(7)
    again = statystyka.bootstrap_report(dict(reversed(list(a.items()))), mean, b=b,
                                       groups=dict(reversed(list(groups.items()))), config=config)
    assert report == again


def test_singleton_groups_equal_classical_bootstrap(config):
    claims = {"a": 1, "b": 2, "c": 7}
    groups = {key: f"https://demagog.org.pl/{key}/" for key in claims}
    report = statystyka.bootstrap_report(claims, mean, groups=groups, config=config)
    assert report.classical.ci_low == report.grouped.ci_low
    assert report.classical.ci_high == report.grouped.ci_high


@pytest.mark.parametrize("groups", [
    {}, {"b": "https://demagog.org.pl/a/"}, {"a": None}, {"a": "article-id"},
    {"a": "https://demagog.org.pl/a/#claim"},
])
def test_group_assignments_must_cover_ids_and_use_article_urls(config, groups):
    with pytest.raises(ValueError):
        bootstrap({"a": 1}, mean, config=config, groups=groups)
