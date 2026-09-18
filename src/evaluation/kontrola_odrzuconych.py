"""How much criterion A+B+C material the topical filter throws away (point 13).

    python -m src.evaluation.kontrola_odrzuconych

The first qualification step rejects claims for lack of a domain and for lack of
alarmist markers. That step is automatic, so it can be wrong in one direction
that matters: a claim it drops never reaches the coder, and no later stage can
recover it. This estimates how often that happens, by coding a random sample of
thirty rejected claims blind and counting how many of them the researcher would
have admitted.

The interval, not the count, is the result. At n = 30 a single claim moves the
observed rate by 3.3 points, so the bare count invites a precision the sample
cannot carry. The interval is Clopper-Pearson: it inverts the exact binomial
test rather than approximating with a normal, which matters here because the
normal approximation is worst exactly where this measurement sits -- a small
sample with a proportion near zero, where it can return a negative lower bound.
Clopper-Pearson is conservative, so the true coverage is at least the nominal
level and the interval never claims more certainty than the draw supports.

Two readings are reported, because `graniczne` is a coded answer and not a
missing one:

* strict -- only `spelnia` counts as material the filter should have kept;
* upper -- `graniczne` counts as well, giving the most pessimistic reading of
  the filter that the coding permits.

Both are given because the sample is small enough that they can differ visibly,
and choosing one silently would hide that the estimate depends on how doubt is
read. Neither is a metric on the test part of the evaluation set: this sample is
drawn from material that was rejected and never enters it.
"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

from scipy.stats import beta

CODING = Path("data/pilot/kodowanie_odrzucone_30_p1.csv")
LEVEL = 0.95


def clopper_pearson(successes: int, total: int, level: float = LEVEL) -> tuple[float, float]:
    """Exact binomial interval by inverting the binomial test.

    The bounds are beta quantiles: the lower is undefined at zero successes and
    the upper at complete success, and both are then clamped to the endpoint,
    which is the correct one-sided reading rather than a fudge.
    """
    if total == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - level
    lower = 0.0 if successes == 0 else beta.ppf(alpha / 2, successes, total - successes + 1)
    upper = 1.0 if successes == total else beta.ppf(1 - alpha / 2, successes + 1,
                                                    total - successes)
    return float(lower), float(upper)


def read_coding(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def report(path: Path = CODING, pool: int | None = None, level: float = LEVEL) -> None:
    rows = read_coding(path)
    total = len(rows)
    counts = collections.Counter(row["wynik"] for row in rows)

    print(f"\n  kontrola czulosci filtra tematycznego, punkt 13")
    print(f"  kodowanie: {path}, twierdzen: {total}\n")
    print(f"  {'wynik':14}{'n':>5}")
    for outcome, count in counts.most_common():
        print(f"  {outcome:14}{count:>5}")

    print(f"\n  odsetek twierdzen spelniajacych A+B+C wsrod odrzuconych, "
          f"przedzial Clopper-Pearson {level:.0%}:\n")
    print(f"  {'odczyt':28}{'k':>4}{'n':>5}{'punktowo':>11}{'przedzial':>20}")
    readings = {
        "scisly, tylko spelnia": counts["spelnia"],
        "gorny, ze granicznymi": counts["spelnia"] + counts["graniczne"],
    }
    for name, successes in readings.items():
        low, high = clopper_pearson(successes, total, level)
        print(f"  {name:28}{successes:>4}{total:>5}{successes / total:>10.1%}"
              f"{f'[{low:.1%}, {high:.1%}]':>20}")

    if pool:
        print(f"\n  przelozenie na cala pule odrzuconych, {pool} twierdzen:")
        for name, successes in readings.items():
            low, high = clopper_pearson(successes, total, level)
            print(f"    {name:28}{round(successes / total * pool):>6} "
                  f"[{round(low * pool)}, {round(high * pool)}]")
        print("\n  Liczby te sa przeniesieniem odsetka z proby na pule, wiec dziedzicza"
              "\n  jej niepewnosc; nie sa policzeniem twierdzen w puli.")

    print("\n  Interpretacja: przy n=30 jedno twierdzenie to 3,3 punktu procentowego,"
          "\n  wiec rozstrzygajacy jest przedzial, nie liczba.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kodowanie", type=Path, default=CODING)
    parser.add_argument("--pula", type=int, default=None,
                        help="licznosc puli odrzuconych, do przelozenia odsetka")
    parser.add_argument("--poziom", type=float, default=LEVEL)
    args = parser.parse_args()
    report(args.kodowanie, args.pula, args.poziom)


if __name__ == "__main__":
    main()
