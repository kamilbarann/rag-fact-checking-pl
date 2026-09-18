"""Finds rows that contradict themselves and writes them out for recoding.

    python -m src.evaluation.sprzeczne data/pilot/kodowanie_walidacja_120_p1.csv

One state is contradictory rather than merely doubtful: criterion A at `tak`
with the domain left at `brak_domeny`. A at `tak` asserts that the claim falls
into one of the seven domains of section 2.1.2, so answering "no domain" in the
same row denies what the row has just asserted. The coder now refuses that
combination, but rows coded before the fix keep it and cannot be repaired by
rule: only the coder knows which of the two answers was meant.

So this writes the affected claims to a blind file in the same format as every
other coding input -- identifier and text, nothing else -- and leaves the
original coding untouched. The recoded rows go to their own output, and merging
them into the main coding is a separate, deliberate step.

Doubt is not contradiction: A at `graniczne` with no domain is a coherent state,
because the coder has not settled whether any domain applies, and it is left
alone here.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.evaluation.koder import NO_DOMAIN, TAK

BLIND_COLUMNS = ["id_twierdzenia", "tekst_twierdzenia"]


def contradictory(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Rows asserting criterion A while denying that any domain applies."""
    return [row for row in rows
            if row.get("A") == TAK and row.get("domena", "") in {NO_DOMAIN, ""}]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_blind(path: Path, rows: list[dict[str, str]], texts: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BLIND_COLUMNS)
        writer.writeheader()
        for row in rows:
            claim_id = row["id_twierdzenia"]
            writer.writerow({"id_twierdzenia": claim_id, "tekst_twierdzenia": texts[claim_id]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kodowanie", type=Path)
    parser.add_argument("--slepy", type=Path,
                        default=Path("data/pilot/walidacja_120.csv"),
                        help="plik z tekstami twierdzen")
    parser.add_argument("--wyjscie", type=Path,
                        default=Path("data/pilot/sprzeczne_do_przekodowania.csv"))
    args = parser.parse_args()

    coding = read_csv(args.kodowanie)
    texts = {r["id_twierdzenia"]: r["tekst_twierdzenia"] for r in read_csv(args.slepy)}
    found = contradictory(coding)

    print(f"  wierszy w kodowaniu: {len(coding)}")
    print(f"  sprzecznych, A=tak przy braku domeny: {len(found)}")
    for row in found:
        print(f"    {row['id_twierdzenia']}   B={row.get('B') or '-':<10} "
              f"wynik={row.get('wynik')}")
    if not found:
        return

    write_blind(args.wyjscie, found, texts)
    print(f"\n  {args.wyjscie}")
    print(f"  przekodowanie: python -m src.evaluation.koder {args.wyjscie} --przebieg 2")
    print("  oryginalne kodowanie nietkniete, pozostale wiersze nietkniete")


if __name__ == "__main__":
    main()
