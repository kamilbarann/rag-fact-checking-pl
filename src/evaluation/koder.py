"""Console tool for coding claims against criterion A+B+C.

Row format and procedure follow sections 7 and 8 of the coding codex.

Shows one claim and nothing else. No verdict, no title, no topic tag, no source
URL, and no proposed classification. Section 8 requires the pilot to be coded
blind and without model suggestions, because coding after a suggestion anchors
the decision and the later kappa would measure agreement with one's own
influence rather than agreement between coders.

Resumable by claim identifier: rows already in the output are skipped, so a
session can be interrupted at any point.

    python -m src.evaluation.koder data/pilot/probka_30.csv
    python -m src.evaluation.koder data/pilot/probka_30.csv --przebieg 2
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import yaml

DOMAINS_CONFIG = Path("config/domeny_demagog.yaml")

# Section 7: one row per claim.
ROW_COLUMNS = [
    "id_twierdzenia",
    "A",              # tak / nie / graniczne
    "domena",
    "B",              # tak / nie / graniczne
    "C1",             # 0 / 1 / ?
    "C2",
    "C3",
    "C4",
    "wynik",          # spelnia / nie_spelnia / graniczne
    "uwaga",
    "czas_sekundy",
]

TAK, NIE, GRANICZNE = "tak", "nie", "graniczne"

ANSWERS = {
    "t": TAK, "tak": TAK, "1": TAK,
    "n": NIE, "nie": NIE, "0": NIE,
    "g": GRANICZNE, "graniczne": GRANICZNE, "?": GRANICZNE,
}

SIGNALS = [
    ("C1", "podwazanie wiarygodnosci instytucji"),
    ("C2", "eksponowanie zagrozenia"),
    ("C3", "logika spisku"),
    ("C4", "manipulacja proporcjami ryzyka"),
]


class Aborted(Exception):
    """The coder asked to stop the session."""


def load_domains() -> list[tuple[str, str]]:
    """The seven domains of criterion A, in the order given by section 2.1.2."""
    config = yaml.safe_load(DOMAINS_CONFIG.read_text(encoding="utf-8"))
    return [(key, spec["nazwa"]) for key, spec in config["domeny"].items()]


def read_claims(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"id_twierdzenia", "tekst_twierdzenia"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"brak kolumn w {path}: {sorted(missing)}")
        return [(row["id_twierdzenia"], row["tekst_twierdzenia"]) for row in reader]


def read_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["id_twierdzenia"] for row in csv.DictReader(handle)}


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #
# Every prompt re-asks on an empty or unrecognised answer. Nothing is defaulted:
# a default would be a suggestion, and a suggestion would anchor the coding.


def ask(prompt: str) -> str:
    try:
        answer = input(prompt).strip()
    except EOFError:
        raise Aborted from None
    if answer.lower() in {":q", ":quit", ":stop"}:
        raise Aborted
    return answer


def ask_criterion(prompt: str) -> str:
    """Asks a criterion. Doubt is recorded as graniczne, never as rejection."""
    while True:
        answer = ANSWERS.get(ask(f"{prompt} [t/n/g] ").lower())
        if answer:
            return answer


def ask_signal(prompt: str) -> str:
    """Asks one alarmist signal. Doubt about a signal is recorded as `?`."""
    while True:
        answer = ask(f"{prompt} [0/1/?] ")
        if answer in {"0", "1", "?"}:
            return answer


NO_DOMAIN = "brak_domeny"


def ask_domain(domains: list[tuple[str, str]], criterion_a: str) -> str:
    """Asks which domain the claim belongs to.

    The seven names are printed because they are the answer space of criterion A,
    not a hint about this claim: the tool never marks one as more likely.

    Zero is an answer as well. Without it the tool forced a choice from the seven
    even where the claim belongs to none of them, which in the first pilot pass
    put a claim about Chanukah under "procesy wyborcze".

    Zero is refused once criterion A stands at `tak`, because A at `tak` means
    exactly that the claim falls into one of the seven domains, and answering
    "no domain" to it states the opposite in the same row. The first pass of the
    validation sample produced eight such rows. Doubt keeps zero available: at
    `graniczne` the coder has not settled which domain applies, or whether any
    does, and forcing a pick there would invent a domain the coding does not
    assert.
    """
    listing = "  ".join(f"{i}:{name}" for i, (_, name) in enumerate(domains, 1))
    allows_none = criterion_a != TAK
    print(f"    {listing}" + ("   0:brak domeny" if allows_none else ""))
    while True:
        answer = ask(f"    domena [{'0' if allows_none else '1'}-{len(domains)}] ")
        if answer == "0":
            if allows_none:
                return NO_DOMAIN
            print("    A na tak znaczy, ze twierdzenie wpada w jedna z domen; "
                  "wskaz ktora albo cofnij A na graniczne")
            continue
        if answer.isdigit() and 1 <= int(answer) <= len(domains):
            return domains[int(answer) - 1][0]


def outcome(criterion_a: str, criterion_b: str | None, signals: list[str] | None) -> str:
    """Derives the `wynik` field from the three criteria.

    A criterion settled negatively makes the conjunction definitely false and
    yields nie_spelnia even when another criterion is doubtful. Doubt anywhere
    else yields graniczne, never rejection. Criterion C is settled negatively
    only when every signal is a definite 0; a `?` among them is doubt, so no
    signal at 1 with at least one at `?` gives graniczne rather than rejection.
    """
    if criterion_a == NIE or criterion_b == NIE:
        return "nie_spelnia"
    if signals is not None and not any(s == "1" for s in signals):
        if any(s == "?" for s in signals):
            return "graniczne"
        # Criterion C settled negatively: no alarmist signal is present at all.
        return "nie_spelnia"
    if GRANICZNE in (criterion_a, criterion_b):
        return "graniczne"
    return "spelnia"


def code_one(claim_id: str, text: str, domains: list[tuple[str, str]]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)

    started = time.monotonic()

    row = {name: "" for name in ROW_COLUMNS}
    row["id_twierdzenia"] = claim_id

    # Section 7: A, then B, then C. A negative decision ends the procedure and
    # the remaining fields stay empty.
    criterion_a = ask_criterion("  A, tematyka w jednej z siedmiu domen?")
    row["A"] = criterion_a

    criterion_b: str | None = None
    signals: list[str] | None = None

    if criterion_a != NIE:
        row["domena"] = ask_domain(domains, criterion_a)
        criterion_b = ask_criterion("  B, twierdzenie o faktach?")
        row["B"] = criterion_b

        if criterion_b != NIE:
            # All four signals are recorded, not only the first one found.
            signals = []
            for name, description in SIGNALS:
                value = ask_signal(f"  {name}, {description}?")
                row[name] = value
                signals.append(value)

    row["wynik"] = outcome(criterion_a, criterion_b, signals)
    row["uwaga"] = ask("  uwaga (Enter, zeby pominac): ")
    row["czas_sekundy"] = f"{time.monotonic() - started:.1f}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Kodowanie twierdzen wedlug kryterium A+B+C.")
    parser.add_argument("wejscie", type=Path, help="plik z kolumnami id_twierdzenia, tekst_twierdzenia")
    parser.add_argument("--przebieg", type=int, default=1,
                        help="numer przejscia; sekcja 8 przewiduje drugie po poprawce kodeksu")
    parser.add_argument("--wyjscie", type=Path, default=None)
    args = parser.parse_args()

    output = args.wyjscie or args.wejscie.with_name(
        f"kodowanie_{args.wejscie.stem}_p{args.przebieg}.csv"
    )
    claims = read_claims(args.wejscie)
    done = read_done(output)
    todo = [(cid, text) for cid, text in claims if cid not in done]

    domains = load_domains()

    print(f"przebieg {args.przebieg}: zakodowano {len(done)} z {len(claims)}, zostalo {len(todo)}")
    print(f"zapis do {output}   (:q konczy sesje)")

    for index, (claim_id, text) in enumerate(todo, 1):
        print(f"\n[{index}/{len(todo)}]", end="")
        try:
            row = code_one(claim_id, text, domains)
        except Aborted:
            print("\nprzerwano, zapisane pozycje pozostaja")
            sys.exit(0)
        append_row(output, row)

    print(f"\ngotowe, {len(claims)} twierdzen zakodowanych -> {output}")


if __name__ == "__main__":
    main()
