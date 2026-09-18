"""Tests for the exact binomial interval used in point 13."""

import math

from src.evaluation.kontrola_odrzuconych import clopper_pearson


def test_interval_contains_the_point_estimate():
    low, high = clopper_pearson(1, 30)
    assert low < 1 / 30 < high


def test_zero_successes_gives_a_lower_bound_of_zero():
    """The normal approximation returns a negative bound here; the exact one
    cannot, which is the reason for choosing it at this sample size."""
    low, high = clopper_pearson(0, 30)
    assert low == 0.0
    assert 0.1 < high < 0.13


def test_complete_success_gives_an_upper_bound_of_one():
    low, high = clopper_pearson(30, 30)
    assert high == 1.0
    assert 0.85 < low < 0.9


def test_one_more_success_visibly_moves_the_interval_at_n_30():
    """The point of reporting the interval: at n=30 a single claim matters."""
    low_one, high_one = clopper_pearson(1, 30)
    low_two, high_two = clopper_pearson(2, 30)
    assert high_two - high_one > 0.04


def test_wider_interval_for_a_higher_level():
    narrow = clopper_pearson(2, 30, level=0.90)
    wide = clopper_pearson(2, 30, level=0.99)
    assert wide[0] < narrow[0] and wide[1] > narrow[1]


def test_empty_sample_is_undefined_not_zero():
    low, high = clopper_pearson(0, 0)
    assert math.isnan(low) and math.isnan(high)
