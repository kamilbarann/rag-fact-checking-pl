"""Tests for the agreement measurement (codex section 8)."""

import math

from src.evaluation.kappa import cohen_kappa, compare


def test_perfect_agreement_gives_one():
    kappa, observed, n = cohen_kappa([("tak", "tak"), ("nie", "nie")] * 5)
    assert kappa == 1.0 and observed == 1.0 and n == 10


def test_kappa_is_undefined_when_one_category_is_used_throughout():
    """Agreement is perfect but chance agreement is too; reporting 1 or 0
    would both mislead, so the value is left undefined."""
    kappa, observed, _ = cohen_kappa([("tak", "tak")] * 8)
    assert math.isnan(kappa)
    assert observed == 1.0


def test_hesitation_is_a_category_of_its_own():
    """Collapsing `graniczne` into `tak` would count a hesitation against a firm
    answer as agreement, inflating the coefficient where coding is least sure."""
    pairs = [("graniczne", "tak")] * 4 + [("tak", "tak")] * 4 + [("nie", "nie")] * 4
    kappa_separate, observed, _ = cohen_kappa(pairs)
    merged = [("tak" if a == "graniczne" else a, b) for a, b in pairs]
    kappa_merged, observed_merged, _ = cohen_kappa(merged)
    assert observed < observed_merged
    assert kappa_separate < kappa_merged


def test_signal_hesitation_is_kept_apart_from_zero():
    pairs = [("?", "0")] * 3 + [("1", "1")] * 3 + [("0", "0")] * 3
    _, observed, _ = cohen_kappa(pairs)
    assert observed == 6 / 9


def test_fields_the_procedure_never_reached_are_dropped_not_counted():
    """An empty field means the coder never got there, not that they said no."""
    coding = {"a": {"A": "nie", "B": ""}, "b": {"A": "tak", "B": "tak"}}
    model = {"a": {"A": "nie", "B": "tak"}, "b": {"A": "tak", "B": "tak"}}
    assert compare(coding, model, "B") == [("tak", "tak")]
    assert len(compare(coding, model, "A")) == 2


def test_claims_the_model_did_not_classify_are_left_out():
    coding = {"a": {"A": "tak"}, "b": {"A": "nie"}}
    model = {"a": {"A": "tak"}}
    assert compare(coding, model, "A") == [("tak", "tak")]
