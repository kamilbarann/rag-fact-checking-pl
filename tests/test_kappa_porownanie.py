"""Tests for the conditional analysis added alongside the v1/v2 comparison."""

from src.evaluation.kappa import DOUBT, cohen_kappa, compare, confident_only


def coding(*values):
    return {f"dmg-{i}": {"id_twierdzenia": f"dmg-{i}", "C1": v}
            for i, v in enumerate(values)}


def model(*values):
    return {f"dmg-{i}": {"id_twierdzenia": f"dmg-{i}", "C1": v}
            for i, v in enumerate(values)}


def test_conditional_analysis_drops_the_researchers_hesitations():
    rows = coding("1", "?", "0")
    assert sorted(confident_only(rows, "C1")) == ["dmg-0", "dmg-2"]


def test_it_drops_claims_rather_than_merging_categories():
    """A merge would score a hesitation against a firm answer as agreement.
    Dropping the claim counts nothing as agreement that was not agreement."""
    rows, answers = coding("?", "1"), model("1", "1")
    merged = [("1", b) for _, b in compare(rows, answers, "C1")]
    conditional = compare(confident_only(rows, "C1"), answers, "C1")
    assert cohen_kappa(merged)[1] == 1.0          # sklejenie: pozorna pelna zgodnosc
    assert len(conditional) == 1                  # analiza warunkowa: jedna para


def test_doubt_covers_both_notations_of_the_codex():
    assert DOUBT == {"graniczne", "?"}


def test_a_field_without_hesitation_is_unchanged():
    rows = coding("1", "0", "1")
    assert confident_only(rows, "C1") == rows


def test_hesitation_on_another_field_does_not_drop_the_claim():
    rows = {"dmg-0": {"id_twierdzenia": "dmg-0", "C1": "1", "C2": "?"}}
    assert sorted(confident_only(rows, "C1")) == ["dmg-0"]
    assert confident_only(rows, "C2") == {}


def test_intracoder_reads_two_codings_of_the_same_claims(tmp_path, capsys):
    """Repeat agreement is reported without claiming an agreement ceiling."""
    import csv

    from src.evaluation.kappa import report_intracoder

    header = ["id_twierdzenia", "A", "domena", "B", "C1", "C2", "C3", "C4", "wynik"]
    rows_a = [["dmg-1", "tak", "zdrowie_publiczne", "tak", "1", "0", "0", "0", "spelnia"],
              ["dmg-2", "nie", "brak_domeny", "", "", "", "", "", "nie_spelnia"]]
    rows_b = [["dmg-1", "tak", "zdrowie_publiczne", "tak", "1", "0", "0", "0", "spelnia"],
              ["dmg-2", "tak", "zdrowie_publiczne", "tak", "0", "0", "0", "0", "nie_spelnia"]]

    paths = []
    for name, rows in (("p1.csv", rows_a), ("p2.csv", rows_b)):
        path = tmp_path / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        paths.append(path)

    report_intracoder(*paths)
    out = capsys.readouterr().out
    assert "wspolnych: 2" in out
    # A field the first pass left empty is dropped, not scored as disagreement.
    assert "ta sama wersja kodeksu" in out
    assert "Nie wyznacza gornej granicy" in out
    assert "Sufit dla zgodnosci" not in out


def test_prevalence_does_not_make_perfect_agreement_uninformative(monkeypatch, capsys):
    from pathlib import Path
    from src.evaluation import kappa
    rows = {str(i): {'wynik': 'spelnia' if i < 9 else 'nie_spelnia',
                     'domena': 'zdrowie_publiczne' if i < 9 else 'brak_domeny'}
            for i in range(10)}
    # Marginals 9/10, 1/10: Pe = .9² + .1² = .82, Po = 1,
    # kappa = (1 - .82)/(1 - .82) = 1, despite 90% prevalence.
    assert kappa.cohen_kappa(kappa.compare(rows, rows, 'wynik')) == (1., 1., 10)
    monkeypatch.setattr(kappa, 'read_coding', lambda path: rows)
    monkeypatch.setattr(kappa, 'read_model', lambda path, run: rows)
    kappa.report(Path('unused'), Path('unused'), 'unused')
    out = capsys.readouterr().out
    assert 'nieinformatywna' not in out
    assert 'rozkladami brzegowymi' in out
    assert 'wlacznie z brak_domeny' in out
    assert len(kappa.compare(rows, rows, 'domena')) == 10
