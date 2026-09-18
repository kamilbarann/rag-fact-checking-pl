"""Tests for the denominators of section 2.4.

These are the tests that matter most in this module: every metric here is a
fraction, and the whole difference between a cautious system and a wrong one
lives in which cases go under the line.
"""

import pytest

from src.evaluation import statystyka
from src.evaluation.metryki import (
    abstention_rate,
    balanced_selective_accuracy,
    false_confirmation_rate,
    false_refutation_rate,
    guard_test_part,
    hit_share,
    hit_table,
    interval,
    overall_accuracy,
    scored_only,
    selective_accuracy,
    share,
    statistics_config,
    structural_error_rate,
)


def r(verdict, reference):
    return {"id_twierdzenia": "x", "werdykt": verdict, "odniesienie": reference,
            "poprawny": verdict is not None and verdict == reference}


# Two correct, one abstention, one structural error.
SAMPLE = [r("obalone", "obalone"), r("potwierdzone", "potwierdzone"),
          r("nierozstrzygnięte", "obalone"), r(None, "obalone")]


def test_overall_accuracy_keeps_abstentions_and_errors_in_the_denominator():
    assert overall_accuracy(SAMPLE) == 2 / 4


def test_selective_accuracy_drops_abstentions_and_errors():
    assert selective_accuracy(SAMPLE) == 2 / 2


def test_the_two_accuracies_differ_exactly_by_what_is_excluded():
    """A system that decides rarely and well scores 100% selective and low
    overall; conflating them would hide that."""
    assert selective_accuracy(SAMPLE) > overall_accuracy(SAMPLE)


def test_abstention_rate_does_not_count_structural_errors():
    """A broken answer is not deliberate caution."""
    assert abstention_rate(SAMPLE) == 1 / 4


def test_structural_errors_are_reported_on_their_own():
    assert structural_error_rate(SAMPLE) == 1 / 4


def test_false_confirmations_are_over_all_false_claims():
    sample = [r("potwierdzone", "obalone"), r("nierozstrzygnięte", "obalone"),
              r("obalone", "obalone"), r("potwierdzone", "potwierdzone")]
    assert false_confirmation_rate(sample) == 1 / 3


def test_abstaining_on_hard_false_claims_does_not_improve_the_directional_error():
    """Restricting the denominator to decided cases would reward abstention."""
    answered = [r("potwierdzone", "obalone"), r("obalone", "obalone")]
    abstained = [r("potwierdzone", "obalone"), r("nierozstrzygnięte", "obalone")]
    assert false_confirmation_rate(answered) == false_confirmation_rate(abstained)


def test_false_refutations_are_over_all_true_claims():
    sample = [r("obalone", "potwierdzone"), r("potwierdzone", "potwierdzone")]
    assert false_refutation_rate(sample) == 1 / 2


def test_balanced_accuracy_averages_the_two_class_sensitivities():
    sample = [r("obalone", "obalone"), r("obalone", "obalone"),
              r("obalone", "potwierdzone"), r("potwierdzone", "potwierdzone")]
    assert balanced_selective_accuracy(sample) == pytest.approx((1.0 + 0.5) / 2)


def test_balanced_accuracy_is_undefined_when_a_class_was_never_decided():
    """Returning the surviving class's value would make an unbalanced number
    carry a balanced name."""
    sample = [r("obalone", "obalone"), r("nierozstrzygnięte", "potwierdzone")]
    assert balanced_selective_accuracy(sample) is None


def test_metrics_are_undefined_on_an_empty_sample():
    assert overall_accuracy([]) is None
    assert selective_accuracy([]) is None
    assert share(0, 0) is None


# --------------------------------------------------------------------------- #


def run_row(claim, field, ids):
    return {"id_twierdzenia": claim, field: [{"id_fragmentu": i} for i in ids]}


def test_hit_needs_every_fragment_of_the_cut_judged():
    """An unjudged fragment makes the claim unscored, never a miss: an absent
    judgement is missing information, not evidence of absence."""
    runs = [run_row("dmg-1", "piatka_gesta", ["a", "b"])]
    table = hit_table(runs, {("dmg-1", "a"): False}, {"Hit@5": "piatka_gesta"}, {"Hit@5": 5})
    assert table["Hit@5"] == {"dmg-1": None}
    assert scored_only(table["Hit@5"]) == {}


def test_one_equivalent_fragment_is_enough_for_a_hit():
    runs = [run_row("dmg-1", "piatka_gesta", ["a", "b"])]
    table = hit_table(runs, {("dmg-1", "a"): False, ("dmg-1", "b"): True}, {"Hit@5": "piatka_gesta"}, {"Hit@5": 5})
    assert table["Hit@5"] == {"dmg-1": True}


def test_the_cut_is_applied_before_judging():
    runs = [run_row("dmg-1", "pula", ["a", "b"])]
    table = hit_table(runs, {("dmg-1", "a"): False, ("dmg-1", "b"): True}, {"H": "pula"}, {"H": 1})
    assert table["H"] == {"dmg-1": False}


def test_inference_comes_from_the_point_29_module():
    """One protocol for every number in the thesis: replications, seed and the
    exact McNemar variant live in config/statystyka.yaml, not here."""
    stats = statistics_config()
    assert stats.n_resamples == 10000 and stats.confidence_level == 0.95


def test_bootstrap_interval_brackets_the_point_estimate():
    observations = {f"dmg-{i}": (i < 30) for i in range(100)}
    result = interval(observations, hit_share, statistics_config())
    assert result.ci_low < 0.30 < result.ci_high


def test_mcnemar_uses_only_discordant_pairs():
    dense = {f"dmg-{i}": i < 45 for i in range(46)}
    rerank = {f"dmg-{i}": i < 40 or i == 45 for i in range(46)}
    test = statystyka.mcnemar(dense, rerank, config=statistics_config())
    assert (test.table[0][1], test.table[1][0]) == (5, 1)
    assert test.discordant_pairs == 6


# --------------------------------------------------------------------------- #


def test_the_test_part_is_refused_before_the_configuration_is_frozen():
    with pytest.raises(SystemExit):
        guard_test_part({"czesc": "testowa", "konfiguracja_zamrozona": False})


def test_the_development_part_is_always_allowed():
    guard_test_part({"czesc": "rozwojowa", "konfiguracja_zamrozona": False})


def test_the_test_part_is_allowed_once_frozen():
    guard_test_part({"czesc": "testowa", "konfiguracja_zamrozona": True})
