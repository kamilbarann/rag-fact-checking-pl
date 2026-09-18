"""Tests for the coding tool. Row format and rules follow section 7 of the codex."""

import csv
from pathlib import Path

from src.evaluation.koder import ROW_COLUMNS, outcome


def test_row_format_matches_section_seven() -> None:
    assert ROW_COLUMNS == [
        "id_twierdzenia", "A", "domena", "B",
        "C1", "C2", "C3", "C4",
        "wynik", "uwaga", "czas_sekundy",
    ]


def test_negative_criterion_settles_the_outcome() -> None:
    # A negative decision ends the procedure; nothing after it was asked.
    assert outcome("nie", None, None) == "nie_spelnia"
    assert outcome("tak", "nie", None) == "nie_spelnia"
    # Every signal a definite zero: criterion C is settled, not doubted.
    assert outcome("tak", "tak", ["0", "0", "0", "0"]) == "nie_spelnia"


def test_doubt_becomes_borderline_never_rejection() -> None:
    assert outcome("graniczne", "tak", ["1", "0", "0", "0"]) == "graniczne"
    assert outcome("tak", "graniczne", ["0", "1", "0", "0"]) == "graniczne"
    assert outcome("graniczne", "graniczne", ["0", "0", "0", "1"]) == "graniczne"


def test_a_doubtful_signal_makes_the_outcome_borderline() -> None:
    """No signal at 1 but at least one at `?`, with A and B settled: graniczne."""
    assert outcome("tak", "tak", ["0", "0", "?", "0"]) == "graniczne"
    assert outcome("tak", "tak", ["?", "?", "?", "?"]) == "graniczne"
    # A signal that is definitely present outranks doubt about another one.
    assert outcome("tak", "tak", ["1", "?", "0", "0"]) == "spelnia"


def test_a_settled_negative_outranks_doubt_elsewhere() -> None:
    """The conjunction is definitely false, so the record does not qualify."""
    assert outcome("graniczne", "nie", None) == "nie_spelnia"
    assert outcome("graniczne", "tak", ["0", "0", "0", "0"]) == "nie_spelnia"
    assert outcome("nie", None, None) == "nie_spelnia"


def test_all_three_criteria_met() -> None:
    assert outcome("tak", "tak", ["1", "1", "0", "0"]) == "spelnia"


def test_blind_sample_carries_nothing_but_the_claim() -> None:
    """The pilot is coded blind: a verdict or a topic in the file would anchor it."""
    path = Path("data/pilot/probka_30.csv")
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["id_twierdzenia", "tekst_twierdzenia"]
        rows = list(reader)
    assert len(rows) == 30
    # The identifier is hashed, so it cannot leak the subject through a slug.
    assert all(r["id_twierdzenia"].startswith("dmg-") for r in rows)
    assert all(len(r["id_twierdzenia"]) == 16 for r in rows)


def test_pilot_and_validation_samples_are_disjoint() -> None:
    pilot = Path("data/pilot/probka_30.csv")
    validation = Path("data/pilot/walidacja_120.csv")
    if not (pilot.exists() and validation.exists()):
        return

    def ids(path: Path) -> set[str]:
        with path.open(encoding="utf-8", newline="") as handle:
            return {row["id_twierdzenia"] for row in csv.DictReader(handle)}

    assert not (ids(pilot) & ids(validation))
    assert len(ids(validation)) == 120


def test_the_hand_coded_set_is_disjoint_from_every_earlier_sample() -> None:
    """The evaluation set is built from these 500 alone, coded under codex v3.

    The validation 120 were coded under version 2 and stay out of it: a set
    assembled from two versions of the decision rules would be an inconsistency
    harder to defend than the smaller size that leaving it out costs.
    """
    parts = [Path(f"data/pilot/kodowanie_reczne_500_czesc{i}.csv") for i in (1, 2)]
    earlier = [Path("data/pilot/probka_30.csv"), Path("data/pilot/walidacja_120.csv"),
               Path("data/pilot/odrzucone_30.csv")]
    if not all(p.exists() for p in parts + earlier):
        return

    def ids(path: Path) -> set[str]:
        with path.open(encoding="utf-8", newline="") as handle:
            return {row["id_twierdzenia"] for row in csv.DictReader(handle)}

    first, second = ids(parts[0]), ids(parts[1])
    assert len(first) == len(second) == 250
    assert not (first & second)
    for path in earlier:
        assert not ((first | second) & ids(path)), f"kolizja z {path}"


def test_assisted_subsample_is_disjoint_from_the_manual_ones() -> None:
    """Section 8 measures kappa on the validation sample, so it must not overlap."""
    paths = {
        name: Path(f"data/pilot/{name}.csv")
        for name in ("probka_30", "walidacja_120", "klasyfikacja_1200")
    }
    if not all(p.exists() for p in paths.values()):
        return

    def ids(path: Path) -> set[str]:
        with path.open(encoding="utf-8", newline="") as handle:
            return {row["id_twierdzenia"] for row in csv.DictReader(handle)}

    pilot, validation, assisted = (ids(paths[n]) for n in
                                   ("probka_30", "walidacja_120", "klasyfikacja_1200"))
    assert len(assisted) == 1200
    assert not (assisted & pilot)
    assert not (assisted & validation)
    assert len(pilot | validation | assisted) == 1350


def test_manual_samples_are_pinned() -> None:
    """The pilot is already coded, so widening a later draw must not move it.

    These identifiers are the ones coded in the first pass. If a change to the
    drawing code shifts them, the coding no longer matches the sample.
    """
    path = Path("data/pilot/probka_30.csv")
    coded = Path("data/pilot/kodowanie_probka_30_p1.csv")
    if not (path.exists() and coded.exists()):
        return

    def ids(p: Path) -> list[str]:
        with p.open(encoding="utf-8", newline="") as handle:
            return [row["id_twierdzenia"] for row in csv.DictReader(handle)]

    assert ids(path) == ids(coded)


def test_no_domain_is_refused_once_criterion_a_stands_at_tak(monkeypatch, capsys) -> None:
    """A at tak asserts that one of the seven domains applies, so answering
    "no domain" in the same row denies what the row has just asserted. The
    first pass of the validation sample produced eight such rows."""
    from src.evaluation import koder

    answers = iter(["0", "3"])
    monkeypatch.setattr(koder, "ask", lambda _prompt: next(answers))
    domains = [(f"d{i}", f"nazwa{i}") for i in range(1, 8)]

    assert koder.ask_domain(domains, koder.TAK) == "d3"
    assert "cofnij A na graniczne" in capsys.readouterr().out


def test_no_domain_stays_available_under_doubt(monkeypatch) -> None:
    """At graniczne the coder has not settled whether any domain applies, and
    forcing a pick would invent one the coding does not assert."""
    from src.evaluation import koder

    monkeypatch.setattr(koder, "ask", lambda _prompt: "0")
    domains = [(f"d{i}", f"nazwa{i}") for i in range(1, 8)]

    assert koder.ask_domain(domains, koder.GRANICZNE) == koder.NO_DOMAIN
