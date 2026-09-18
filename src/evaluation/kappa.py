"""Cohen's kappa between the researcher's coding and the assisted classification.

    python -m src.evaluation.kappa --przebieg kappa-120-001

Reported separately for the outcome, for criterion A, for criterion B and for
each of the four C signals, together with the disagreement table, because the
shape of the disagreement says more than the single number.

`graniczne` and `?` are categories of their own and are never collapsed into
another. Collapsing them would count a hesitation coded on one side and a firm
answer on the other as agreement, which inflates the coefficient exactly where
the coding is least certain -- the place the measurement exists to expose.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

FIELDS = ("wynik", "A", "B", "C1", "C2", "C3", "C4")

# Doubt, in the two notations the coding codex uses: `graniczne` for a criterion,
# `?` for a signal. Never merged with anything; used only to describe where the
# disagreements sit.
DOUBT = frozenset({"graniczne", "?"})


def cohen_kappa(pairs: list[tuple[str, str]]) -> tuple[float, float, int]:
    """Kappa, observed agreement and the number of compared items.

    Chance agreement uses the marginals of both raters, so a category one rater
    never used contributes nothing to it.
    """
    if not pairs:
        return float("nan"), float("nan"), 0
    total = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / total
    first = collections.Counter(a for a, _ in pairs)
    second = collections.Counter(b for _, b in pairs)
    expected = sum(first[c] * second[c] for c in set(first) | set(second)) / (total * total)
    if expected == 1.0:
        # Both raters used one category throughout: agreement is perfect but
        # kappa is undefined, and reporting 0 or 1 here would both mislead.
        return float("nan"), observed, total
    return (observed - expected) / (1 - expected), observed, total


def read_coding(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["id_twierdzenia"]: row for row in csv.DictReader(handle)}


def read_model(path: Path, run_id: str) -> dict[str, dict[str, Any]]:
    """Only the named run: records from other runs used other models."""
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id_przebiegu") == run_id and not row.get("blad"):
                rows[row["id_twierdzenia"]] = row
    return rows


def compare(coding: dict[str, dict[str, str]], model: dict[str, dict[str, Any]],
            field: str) -> list[tuple[str, str]]:
    """Pairs for one field, over the claims both sides actually decided.

    A field the researcher left empty means the procedure never reached it, so
    the pair is dropped rather than counted as a disagreement with whatever the
    model wrote there.
    """
    pairs: list[tuple[str, str]] = []
    for claim_id, row in sorted(coding.items()):
        other = model.get(claim_id)
        if other is None:
            continue
        mine, theirs = row.get(field, ""), str(other.get(field, ""))
        if mine == "" or theirs == "":
            continue
        pairs.append((mine, theirs))
    return pairs


def confident_only(coding: dict[str, dict[str, str]],
                   field: str) -> dict[str, dict[str, str]]:
    """The claims where the researcher did not hesitate on this field.

    Conditional analysis, NOT a second measure of agreement. It answers one
    question -- how much of the disagreement sits on the researcher's hesitations
    -- and it answers it by changing the denominator, which makes the number
    incomparable with the headline kappa above. The headline number is the one
    computed on everything.

    This is not a merge of `graniczne` and `?` into a neighbouring category. A
    merge would score a hesitation on one side against a firm answer on the other
    as agreement; this drops those claims instead, so nothing is counted as
    agreement that was not agreement.
    """
    return {claim: row for claim, row in coding.items()
            if row.get(field, "") not in DOUBT}


def report_conditional(coding: dict[str, dict[str, str]],
                       model: dict[str, dict[str, Any]]) -> None:
    print(f"\n  ANALIZA WARUNKOWA, wylacznie twierdzenia bez wahania badacza:")
    print(f"  {'pole':8}{'kappa':>10}{'zgodnosc':>11}{'n':>7}{'odrzuconych':>13}")
    for field in FIELDS:
        full = compare(coding, model, field)
        subset = compare(confident_only(coding, field), model, field)
        kappa, observed, count = cohen_kappa(subset)
        kappa_text = "  nieokr." if kappa != kappa else f"{kappa:>10.3f}"
        observed_text = "     -" if observed != observed else f"{observed:>11.1%}"
        print(f"  {field:8}{kappa_text}{observed_text}{count:>7}{len(full) - count:>13}")
    print("  To jest inny mianownik, a nie druga miara zgodnosci: liczby nie sa"
          "\n  porownywalne z tabela glowna i nie zastepuja jej. Sluza wylacznie"
          "\n  odpowiedzi na pytanie, ile niezgodnosci siedzi na wahaniach badacza.")


def report(coding_path: Path, journal: Path, run_id: str,
           conditional: bool = False) -> None:
    coding = read_coding(coding_path)
    model = read_model(journal, run_id)
    common = sorted(set(coding) & set(model))
    print(f"  kodowanie badacza: {len(coding)}, klasyfikacja modelu: {len(model)}, "
          f"wspolnych: {len(common)}")
    if len(common) < len(coding):
        print(f"  UWAGA: model nie sklasyfikowal {len(coding) - len(common)} twierdzen; "
              f"ponizsze liczby dotycza wylacznie czesci wspolnej")
    if not common:
        print("\n  brak czesci wspolnej, kappy nie da sie policzyc")
        return

    print(f"\n  {'pole':8}{'kappa':>10}{'zgodnosc':>11}{'n':>7}")
    for field in FIELDS:
        pairs = compare(coding, model, field)
        kappa, observed, count = cohen_kappa(pairs)
        kappa_text = "  nieokr." if kappa != kappa else f"{kappa:>10.3f}"
        observed_text = "     -" if observed != observed else f"{observed:>11.1%}"
        print(f"  {field:8}{kappa_text}{observed_text}{count:>7}")

    print(f"\n  rozklady brzegowe, bez nich kappy nie da sie odczytac:")
    for field in FIELDS:
        pairs = compare(coding, model, field)
        if not pairs:
            continue
        mine = collections.Counter(a for a, _ in pairs)
        theirs = collections.Counter(b for _, b in pairs)
        print(f"    {field:6} badacz {dict(mine.most_common())}")
        print(f"    {'':6} model  {dict(theirs.most_common())}")
        dominant = max(mine.values()) / len(pairs)
        if dominant >= 0.9:
            # Prevalence can affect kappa through both marginal distributions.
            # It does not by itself establish that the coefficient is uninformative.
            print(f"    {'':6} UWAGA: jedna kategoria to {dominant:.0%} kodowan badacza; "
                  "interpretuj kappe razem ze zgodnoscia obserwowana, oboma "
                  "rozkladami brzegowymi i tabela niezgodnosci")

    print(f"\n  udzial niezgodnosci z udzialem watpliwosci (graniczne albo ?):")
    for field in FIELDS:
        pairs = compare(coding, model, field)
        wrong = [(a, b) for a, b in pairs if a != b]
        if not wrong:
            continue
        doubt = sum(1 for a, b in wrong if DOUBT & {a, b})
        print(f"    {field:6} {doubt:>3} z {len(wrong):>3} niezgodnosci "
              f"({doubt / len(wrong):.0%})")
    print("    Watpliwosci nie sklejam z zadna inna kategoria: zgodnosc po sklejeniu"
          "\n    liczylaby wahanie jednej strony i stanowcza odpowiedz drugiej jako zgode,"
          "\n    czyli zawyzalaby wynik dokladnie tam, gdzie kodowanie jest najmniej pewne."
          "\n    Powyzsze jest rozkladem niezgodnosci, nie druga miara zgodnosci.")

    print("\n  tabela niezgodnosci, gdzie badacz dal X, a model Y:")
    for field in FIELDS:
        pairs = compare(coding, model, field)
        wrong = collections.Counter((a, b) for a, b in pairs if a != b)
        if not wrong:
            continue
        print(f"\n    {field}:")
        for (mine, theirs), count in wrong.most_common():
            print(f"      badacz {mine:<12} model {theirs:<12} {count:>4}")

    print("\n  porownanie niepustych wartosci pola domena po obu stronach "
          "(wlacznie z brak_domeny):")
    pairs = compare(coding, model, "domena")
    kappa, observed, count = cohen_kappa(pairs)
    kappa_text = "nieokreslona" if kappa != kappa else f"{kappa:.3f}"
    print(f"    kappa {kappa_text}, zgodnosc {observed:.1%}, n={count}")
    wrong = collections.Counter((a, b) for a, b in pairs if a != b)
    for (mine, theirs), n in wrong.most_common(10):
        print(f"      badacz {mine:<24} model {theirs:<24} {n:>4}")

    if conditional:
        report_conditional(coding, model)


def report_intracoder(first_path: Path, second_path: Path) -> None:
    """Intra-coder reliability: the same coder, the same claims, twice.

    Reported the same way as agreement with a model, and for the same reason: the
    shape of the disagreement carries more than the coefficient. What differs is
    what the number means. Repeat agreement describes stability under the coding
    conditions; it is not an upper bound on agreement with another rater or model.

    Both passes must use the same version of the codex. A repeat coded under a
    revised codex measures the effect of the revision, not reliability, and the
    two cannot be separated afterwards.
    """
    first = read_coding(first_path)
    second = read_coding(second_path)
    common = sorted(set(first) & set(second))
    print(f"  przejscie pierwsze: {len(first)}, przejscie drugie: {len(second)}, "
          f"wspolnych: {len(common)}")
    if not common:
        print("\n  brak czesci wspolnej, rzetelnosci nie da sie policzyc")
        return
    if len(common) < 30:
        print(f"  UWAGA: {len(common)} par to malo jak na kappe; jedna zmieniona "
              f"decyzja przesuwa wynik o okolo {1 / len(common):.1%} zgodnosci")
    print("  UWAGA: oba przejscia musza byc kodowane ta sama wersja kodeksu."
          "\n  Powtorka pod zmieniona wersja mierzy skutek zmiany, nie rzetelnosc,"
          "\n  a rozdzielic tego potem nie sposob.")

    print(f"\n  {'pole':8}{'kappa':>10}{'zgodnosc':>11}{'n':>7}")
    for field in FIELDS:
        pairs = compare(first, second, field)
        kappa, observed, count = cohen_kappa(pairs)
        kappa_text = "  nieokr." if kappa != kappa else f"{kappa:>10.3f}"
        observed_text = "     -" if observed != observed else f"{observed:>11.1%}"
        print(f"  {field:8}{kappa_text}{observed_text}{count:>7}")

    print("\n  tabela niezgodnosci, gdzie przejscie pierwsze dalo X, a drugie Y:")
    for field in FIELDS:
        wrong = collections.Counter(
            (a, b) for a, b in compare(first, second, field) if a != b)
        if not wrong:
            continue
        print(f"\n    {field}:")
        for (before, after), count in wrong.most_common():
            print(f"      pierwsze {before:<12} drugie {after:<12} {count:>4}")

    pairs = compare(first, second, "domena")
    kappa, observed, count = cohen_kappa(pairs)
    kappa_text = "nieokreslona" if kappa != kappa else f"{kappa:.3f}"
    print(f"\n  domena: kappa {kappa_text}, zgodnosc {observed:.1%}, n={count}")

    outcome = cohen_kappa(compare(first, second, "wynik"))[0]
    if outcome == outcome:
        print(f"\n  Kappa powtorzonych ocen wyniku: {outcome:.3f}."
              "\n  Nie wyznacza gornej granicy zgodnosci z modelem ani innym koderem."
              "\n  Przy roznych wersjach kodeksu nie jest pomiarem rzetelnosci"
              "\n  przy stalym instrumencie (korekta w decyzjach z 9 wrzesnia).")


def compare_runs(coding_path: Path, journal: Path, runs: list[str]) -> None:
    """Two or more prompt versions side by side, on the same coding.

    The point of the table is to separate the instrument from the material: the
    claims, the coding and the model are identical across the runs, so whatever
    moves is the prompt.
    """
    coding = read_coding(coding_path)
    models = {run: read_model(journal, run) for run in runs}
    for run, model in models.items():
        print(f"  {run:22} sklasyfikowanych: {len(model)}")

    header = "".join(f"{run:>16}" for run in runs)
    print(f"\n  kappa Cohena wobec kodowania badacza\n  {'pole':8}{header}")
    for field in FIELDS:
        cells = ""
        for run in runs:
            kappa, _, count = cohen_kappa(compare(coding, models[run], field))
            cells += f"{'nieokr.' if kappa != kappa else f'{kappa:.3f}':>16}"
        print(f"  {field:8}{cells}")

    print(f"\n  zgodnosc obserwowana\n  {'pole':8}{header}")
    for field in FIELDS:
        cells = ""
        for run in runs:
            _, observed, count = cohen_kappa(compare(coding, models[run], field))
            cells += f"{'-' if observed != observed else f'{observed:.1%}':>16}"
        print(f"  {field:8}{cells}")

    print(f"\n  ile razy model uzyl kategorii watpliwosci\n  {'pole':8}{header}")
    for field in FIELDS:
        cells = ""
        for run in runs:
            pairs = compare(coding, models[run], field)
            cells += f"{sum(1 for _, b in pairs if b in DOUBT):>16}"
        print(f"  {field:8}{cells}")
    print("  Kodowanie badacza jest w obu kolumnach to samo, wiec roznica pochodzi"
          "\n  wylacznie ze zmiany instrukcji.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kodowanie", type=Path,
                        default=Path("data/pilot/kodowanie_walidacja_120_p1.csv"))
    parser.add_argument("--dziennik", type=Path,
                        default=Path("data/runs/klasyfikacja_abc.jsonl"))
    parser.add_argument("--warunkowa", action="store_true",
                        help="dolacz analize warunkowa na twierdzeniach bez wahania")
    parser.add_argument("--porownaj", nargs="+", default=None,
                        help="zestaw dwa lub wiecej przebiegow obok siebie")
    parser.add_argument("--przebieg", default="kappa-120-001")
    parser.add_argument("--wewnatrzkodowa", nargs=2, type=Path, default=None,
                        metavar=("PRZEJSCIE1", "PRZEJSCIE2"),
                        help="rzetelnosc wewnatrzkodowa: dwa kodowania tych samych twierdzen")
    args = parser.parse_args()
    if args.wewnatrzkodowa:
        report_intracoder(*args.wewnatrzkodowa)
        return
    if args.porownaj:
        compare_runs(args.kodowanie, args.dziennik, args.porownaj)
        return
    report(args.kodowanie, args.dziennik, args.przebieg, args.warunkowa)


if __name__ == "__main__":
    main()
