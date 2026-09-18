"""The three numbers the pilot is run for (section 8 of the coding codex).

    python -m src.evaluation.raport_pilotazu data/pilot/kodowanie_probka_30_p1.csv

Reports the share meeting A+B+C, the median decision time and the share of
borderline decisions. Reads only what the coder wrote; it never touches the key.
"""

from __future__ import annotations

import argparse
import collections
import csv
import statistics
from pathlib import Path
from typing import Any


def read_coding(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def report(rows: list[dict[str, Any]]) -> None:
    total = len(rows)
    if not total:
        raise SystemExit("plik nie zawiera zadnego wiersza")

    outcomes = collections.Counter(r["wynik"] for r in rows)
    meets = outcomes.get("spelnia", 0)
    borderline = outcomes.get("graniczne", 0)
    times = [float(r["czas_sekundy"]) for r in rows if r.get("czas_sekundy")]

    print(f"  zakodowanych twierdzen            : {total}")
    print(f"  odsetek spelniajacych A+B+C       : {meets}/{total}  {meets/total:.1%}")
    print(f"  mediana czasu decyzji             : {statistics.median(times):.1f} s")
    print(f"  odsetek granicznych               : {borderline}/{total}  {borderline/total:.1%}")

    print("\n  rozklad wyniku:")
    for value, count in outcomes.most_common():
        print(f"     {value:14} {count:4}  {count/total:6.1%}")

    coded_c = [r for r in rows if r["C1"] != ""]

    # Where the coder hesitated, counted separately for every criterion and every
    # signal: this is what points at the decision rule most in need of sharpening
    # when the codex is revised after the pilot.
    print("\n  gdzie padlo wahanie:")
    for field in ("A", "B"):
        asked = [r for r in rows if r[field] != ""]
        n = sum(1 for r in asked if r[field] == "graniczne")
        share = f"{n/len(asked):6.1%}" if asked else "     -"
        print(f"     {field:14} {n:4} / {len(asked):<4} {share}")
    for signal in ("C1", "C2", "C3", "C4"):
        n = sum(1 for r in coded_c if r[signal] == "?")
        share = f"{n/len(coded_c):6.1%}" if coded_c else "     -"
        print(f"     {signal:14} {n:4} / {len(coded_c):<4} {share}")

    if coded_c:
        print(f"\n  sygnaly C obecne, na {len(coded_c)} twierdzeniach doprowadzonych do kroku C:")
        for signal in ("C1", "C2", "C3", "C4"):
            n = sum(1 for r in coded_c if r[signal] == "1")
            print(f"     {signal:14} {n:4}  {n/len(coded_c):6.1%}")
        multiple = sum(
            1 for r in coded_c
            if sum(1 for s in ("C1", "C2", "C3", "C4") if r[s] == "1") > 1
        )
        print(f"     wiecej niz jeden {multiple:4}  {multiple/len(coded_c):6.1%}")

    if times:
        print(f"\n  czas decyzji: min {min(times):.0f} s, mediana "
              f"{statistics.median(times):.0f} s, max {max(times):.0f} s, "
              f"lacznie {sum(times)/60:.0f} min")

    # Rows with no domain are left out of the distribution rather than counted
    # under some seventh-best fit: they carry no domain information.
    domains = collections.Counter(
        r["domena"] for r in rows if r["domena"] and r["domena"] != "brak_domeny"
    )
    without = sum(1 for r in rows if r["domena"] == "brak_domeny")
    if domains:
        print("\n  domeny przypisane:")
        for domain, count in domains.most_common():
            print(f"     {domain:26} {count:4}")
        print(f"     {'(brak domeny, poza rozkladem)':26} {without:4}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plik", type=Path)
    args = parser.parse_args()
    report(read_coding(args.plik))


if __name__ == "__main__":
    main()
