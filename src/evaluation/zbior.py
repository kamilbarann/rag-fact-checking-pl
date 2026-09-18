"""Assembles the evaluation set: reference group, independence groups, split.

    python -m src.evaluation.zbior grupa_odniesienia
    python -m src.evaluation.zbior podzial

Both stages read the researcher's own coding and must not be run before it
exists. They used to read the assisted-classification journal; the approved
protocol now uses manual qualification. Pilot kappa 0.67 compared different
codebooks: it is neither fixed-instrument reliability nor a model-agreement
ceiling (see the 2026-09-09 correction in docs/decyzje.md).
Neither stage computes any metric: the split only assigns claims,
and the test part stays untouched until the configuration is frozen. Before that
moment the test part does not exist as a thing to measure.

Every coding file listed in the configuration must come from ONE version of the
codex. The validation sample of 120 was coded under version 2 and is excluded on
purpose: a set assembled from two versions of the decision rules would be an
inconsistency harder to defend than the smaller size that leaving it out costs.

Independence (section 3.3.2): a group is one Demagog article. Claims from one
article share a source, a justification and often wording, so letting them fall
on both sides of the split would leak the answer from development into test.
The draw therefore runs over groups, never over claims.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path("config/zbior.yaml")


@dataclass
class Claim:
    id: str
    grupa: str
    werdykt: str
    werdykt_mapped: str
    wynik: str
    domena: str
    tekst: str = ""


@dataclass
class Group:
    """One Demagog article and every claim taken from it."""

    key: str
    claims: list[Claim] = field(default_factory=list)

    @property
    def stratum(self) -> str:
        """The verdict that stands for the whole group when stratifying.

        A group can hold claims with different verdicts, so the stratum is the
        most common one in it, with ties broken by name to keep the assignment
        reproducible.
        """
        counts = collections.Counter(claim.werdykt_mapped for claim in self.claims)
        best = max(counts.values())
        return sorted(name for name, count in counts.items() if count == best)[0]


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_classification(path: Path) -> dict[str, dict[str, Any]]:
    """The last successful record per claim, from the JSONL journal.

    Kept for reporting the assisted classification, which is now a result in its
    own right rather than an instrument. It no longer feeds the evaluation set:
    see `read_coding`.
    """
    labels: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("blad"):
                labels[row["id_twierdzenia"]] = row
    return labels


def read_coding(paths: list[str] | list[Path]) -> dict[str, dict[str, Any]]:
    """The researcher's own coding, which is what the evaluation set is built on.

    The approved protocol uses manual qualification. Pilot kappa 0.67 compared
    different codebooks and supplies neither fixed-instrument reliability nor
    an upper bound for model agreement; that correction does not change the
    qualification method (docs/decyzje.md, 2026-09-09).

    Only files coded under one version of the codex may be listed here. The
    validation sample of 120 was coded under version 2 and is deliberately absent:
    an evaluation set assembled from two versions of the decision rules would be
    an inconsistency harder to defend than the smaller size that leaving it out
    costs. Those 120 stay where they belong, in the comparison with the assisted
    classification.
    """
    labels: dict[str, dict[str, Any]] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                claim = row["id_twierdzenia"]
                if claim in labels:
                    raise SystemExit(f"twierdzenie {claim} wystepuje w dwoch plikach "
                                     f"kodowania; czesci maja byc rozlaczne")
                labels[claim] = row
    return labels


def read_records(path: Path) -> dict[str, dict[str, Any]]:
    """Admitted Demagog records keyed by the claim identifier used everywhere."""
    from src.evaluation.probki import claim_id

    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("admission_route"):
                records[claim_id(row)] = row
    return records


# --------------------------------------------------------------------------- #
# point 17: the reference group
# --------------------------------------------------------------------------- #


def reference_group(
    labels: dict[str, dict[str, Any]], records: dict[str, dict[str, Any]]
) -> list[Claim]:
    """True claims meeting A and B, criterion C not required (section 2.1.2).

    Its role is to check whether the system refutes true information, so C is
    deliberately not required: requiring it would keep only true claims that
    happen to be phrased alarmingly, which is a different and much narrower
    population. The group does not isolate the effect of alarmist style, since
    it differs from the main part both in truth value and in signal strength;
    section 2.1.2 states that limitation and it is not repaired here.
    """
    chosen: list[Claim] = []
    for claim_id, label in labels.items():
        record = records.get(claim_id)
        if record is None:
            continue
        if record.get("verdict_mapped") != "potwierdzone":
            continue
        # A and B on yes; a borderline reading is not enough for a group whose
        # whole purpose is to be a clean negative control.
        if label.get("A") != "tak" or label.get("B") != "tak":
            continue
        chosen.append(Claim(
            id=claim_id,
            grupa=record["url"],
            werdykt=record.get("verdict", ""),
            werdykt_mapped=record.get("verdict_mapped", ""),
            wynik=label.get("wynik", ""),
            domena=label.get("domena", ""),
            tekst=record.get("claim", ""),
        ))
    return sorted(chosen, key=lambda c: c.id)


# --------------------------------------------------------------------------- #
# point 18: independence groups and the split
# --------------------------------------------------------------------------- #


def build_groups(claims: list[Claim]) -> list[Group]:
    """One group per article address (section 3.3.2)."""
    groups: dict[str, Group] = {}
    for claim in claims:
        groups.setdefault(claim.grupa, Group(key=claim.grupa)).claims.append(claim)
    return [groups[key] for key in sorted(groups)]


def split_groups(
    groups: list[Group], target: float, seed: int
) -> tuple[list[Group], list[Group]]:
    """Assign whole groups to development and test, greedily, per stratum.

    Exact stratification is unreachable: groups vary in size, so the share of
    claims cannot be fixed in advance by choosing groups. The assignment is
    therefore greedy -- each group goes to whichever side is further below its
    target share within that stratum -- and the achieved proportions are what
    gets reported, never the assumed ones.
    """
    rng = random.Random(seed)
    development: list[Group] = []
    test: list[Group] = []
    counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])

    by_stratum: dict[str, list[Group]] = collections.defaultdict(list)
    for group in groups:
        by_stratum[group.stratum].append(group)

    for stratum in sorted(by_stratum):
        members = by_stratum[stratum]
        rng.shuffle(members)
        # Largest first: a big group placed late is what pushes the proportions
        # off, because there is no room left to compensate for it.
        members.sort(key=lambda g: -len(g.claims))
        for group in members:
            dev_count, test_count = counts[stratum]
            total = dev_count + test_count
            share = dev_count / total if total else 0.0
            if share < target:
                development.append(group)
                counts[stratum][0] += len(group.claims)
            else:
                test.append(group)
                counts[stratum][1] += len(group.claims)
    return development, test


def proportions(development: list[Group], test: list[Group]) -> dict[str, Any]:
    """What the assignment actually achieved, per stratum and overall."""
    def tally(groups: list[Group]) -> collections.Counter:
        return collections.Counter(
            claim.werdykt_mapped for group in groups for claim in group.claims
        )

    dev, tst = tally(development), tally(test)
    rows: dict[str, Any] = {}
    for stratum in sorted(set(dev) | set(tst)):
        total = dev[stratum] + tst[stratum]
        rows[stratum] = {
            "rozwojowa": dev[stratum],
            "testowa": tst[stratum],
            "udzial_rozwojowej": round(dev[stratum] / total, 4) if total else None,
        }
    total = sum(dev.values()) + sum(tst.values())
    rows["RAZEM"] = {
        "rozwojowa": sum(dev.values()),
        "testowa": sum(tst.values()),
        "udzial_rozwojowej": round(sum(dev.values()) / total, 4) if total else None,
    }
    return rows


def assert_disjoint(development: list[Group], test: list[Group]) -> None:
    """No article may appear on both sides. This is the point of the grouping."""
    shared = {g.key for g in development} & {g.key for g in test}
    if shared:
        raise AssertionError(
            f"grupy niezaleznosci po obu stronach podzialu: {sorted(shared)[:5]}"
        )


def cmd_reference(config: dict[str, Any]) -> None:
    labels = read_coding(config["kodowanie"])
    records = read_records(Path(config["rekordy"]))
    chosen = reference_group(labels, records)
    out = Path(config["wyjscie_grupa_odniesienia"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for claim in chosen:
            handle.write(json.dumps(claim.__dict__, ensure_ascii=False) + "\n")
    print(f"  grupa odniesienia: {len(chosen)} twierdzen -> {out}")
    print(f"  grup niezaleznosci w niej: {len(build_groups(chosen))}")


def cmd_split(config: dict[str, Any]) -> None:
    labels = read_coding(config["kodowanie"])
    records = read_records(Path(config["rekordy"]))
    claims = [
        Claim(id=cid, grupa=records[cid]["url"],
              werdykt=records[cid].get("verdict", ""),
              werdykt_mapped=records[cid].get("verdict_mapped", ""),
              wynik=label.get("wynik", ""), domena=label.get("domena", ""),
              tekst=records[cid].get("claim", ""))
        for cid, label in sorted(labels.items())
        if cid in records and label.get("wynik") == "spelnia"
    ]
    groups = build_groups(claims)
    development, test = split_groups(groups, float(config["udzial_rozwojowej"]),
                                     int(config["ziarno"]))
    assert_disjoint(development, test)

    out = Path(config["wyjscie_podzial"])
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ziarno": config["ziarno"],
        "udzial_zakladany": config["udzial_rozwojowej"],
        "grup": len(groups),
        "grup_rozwojowa": len(development),
        "grup_testowa": len(test),
        "proporcje_osiagniete": proportions(development, test),
        "rozwojowa": sorted(c.id for g in development for c in g.claims),
        "testowa": sorted(c.id for g in test for c in g.claims),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  grup niezaleznosci: {len(groups)}")
    print(f"  {'warstwa':22}{'rozwojowa':>12}{'testowa':>10}{'udzial':>10}")
    for stratum, row in payload["proporcje_osiagniete"].items():
        print(f"  {stratum:22}{row['rozwojowa']:>12}{row['testowa']:>10}"
              f"{row['udzial_rozwojowej']:>10}")
    print(f"\n  {out}")
    print("  UWAGA: na czesci testowej nie liczy sie zadnej metryki przed"
          " zamrozeniem konfiguracji.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etap", choices=["grupa_odniesienia", "podzial"])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    config = load_config(args.config)
    {"grupa_odniesienia": cmd_reference, "podzial": cmd_split}[args.etap](config)


if __name__ == "__main__":
    main()
