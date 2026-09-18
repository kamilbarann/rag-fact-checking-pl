"""Draws the pilot and validation samples for manual coding (section 3.3.1).

Two files per sample. The blind one carries nothing but the claim identifier and
the claim text, because the pilot is coded blind: a verdict, a title or a topic
tag visible while coding would anchor the decision. The key, with the full
metadata, is written separately and opened only once coding is finished.

The draw is reproducible: one seed, recorded in the manifest, and the two samples
are disjoint by construction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.corpus.demagog import RECORDS_PATH, load_config

OUT_DIR = Path("data/pilot")
SEED = 20260906

# Size of the subsample handed to the assisted classification (section 8).
ASSISTED = 1200

# Claims coded by hand for the evaluation set, drawn from that subsample.
MANUAL = 500

BLIND_COLUMNS = ["id_twierdzenia", "tekst_twierdzenia"]
KEY_COLUMNS = [
    "id_twierdzenia",
    "url",
    "claim_index",
    "part",
    "published_at",
    "verdict",
    "verdict_raw",
    "verdict_mapped",
    "topics",
    "domains",
    "admission_route",
    "speaker",
    "claims_on_page",
]


@dataclass
class Sample:
    name: str
    size: int


def claim_id(record: dict[str, Any]) -> str:
    """Stable identifier for a claim: the page it came from plus its index.

    Hashed so that the identifier carries no readable topic hint into the blind
    file, and prefixed so that it stays greppable in the logs.
    """
    raw = f"{record['url']}#{record['claim_index']}"
    return "dmg-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def admitted_records(path: Path = RECORDS_PATH) -> list[dict[str, Any]]:
    """Every claim that passed step one, in a fixed order so the draw is stable."""
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("admission_route"):
                records.append(record)
    records.sort(key=lambda r: (r["url"], r["claim_index"]))
    return records


def write_blind(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(BLIND_COLUMNS)
        for record in records:
            writer.writerow([claim_id(record), record["claim"]])


def write_key(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(KEY_COLUMNS)
        for record in records:
            row = []
            for column in KEY_COLUMNS:
                if column == "id_twierdzenia":
                    row.append(claim_id(record))
                else:
                    value = record.get(column)
                    row.append("|".join(value) if isinstance(value, list) else value)
            writer.writerow(row)


def read_ids(path: Path) -> list[str]:
    """Claim identifiers from a blind file, in the order it holds them."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [row["id_twierdzenia"] for row in csv.DictReader(handle)]


def rejected_records(path: Path = RECORDS_PATH) -> list[dict[str, Any]]:
    """Claims the topical filter of step one turned away, and only those.

    The population is deliberately narrow: records that were read without any
    rejection and whose verdict is not `nieweryfikowalne`, yet which no topic
    tag, conspiracy marker or missing-tag rule let through. Verdict and language
    rejections are excluded, because what is being measured is the sensitivity
    of the topical filter, and a claim thrown out for its verdict says nothing
    about that.
    """
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("rejected"):
                continue
            if record.get("verdict") == "nieweryfikowalne":
                continue
            if record.get("admission_route"):
                continue
            records.append(record)
    records.sort(key=lambda r: (r["url"], r["claim_index"]))
    return records


def draw_rejected(seed: int = SEED, size: int = 30) -> dict[str, Any]:
    """Section 3.3.1 point 13: the sensitivity measurement of the topical filter.

    Drawn with its own generator from a population disjoint from the admitted
    one, so it cannot move the samples already coded.
    """
    population = rejected_records()
    drawn = random.Random(seed + 3).sample(population, size)
    write_blind(OUT_DIR / "odrzucone_30.csv", drawn)
    write_key(OUT_DIR / "klucz_odrzucone_30.csv", drawn)
    return {
        "ziarno": seed + 3,
        "populacja_odrzuconych": len(population),
        "wylosowano": len(drawn),
        "plik_slepy": str(OUT_DIR / "odrzucone_30.csv"),
        "plik_klucza": str(OUT_DIR / "klucz_odrzucone_30.csv"),
    }


def draw_manual(seed: int = SEED, size: int = MANUAL, parts: int = 2) -> dict[str, Any]:
    """The claims the researcher codes by hand, drawn from the 1200 subsample.

    The approved protocol uses manual qualification, and this draws its material.
    Pilot kappa 0.67 compared different codebooks, not fixed-instrument reliability,
    and does not bound agreement with a model. Correcting that argument does not
    change the qualification method (docs/decyzje.md, 2026-09-09).

    Drawn from `klasyfikacja_1200.csv` rather than from the whole admitted
    population, so the hand-coded set stays a subset of the subsample already
    described in the thesis and nothing new has to be justified. Disjointness
    from the pilot, the validation sample and the rejected thirty holds by
    construction: the 1200 were drawn from what those left behind, and the
    rejected thirty come from a population that excludes admitted claims
    entirely. It is asserted below anyway.

    Split into equal parts so the coding can be done in sittings without the
    split itself becoming a decision made halfway through.
    """
    population = admitted_records()
    by_id = {claim_id(record): record for record in population}
    subsample_ids = read_ids(OUT_DIR / "klasyfikacja_1200.csv")
    subsample = [by_id[i] for i in subsample_ids if i in by_id]
    if len(subsample) != len(subsample_ids):
        raise SystemExit("podproba 1200 nie zgadza sie z populacja; przelicz probki")

    drawn = random.Random(seed + 4).sample(subsample, size)
    chunk = size // parts
    written = []
    for index in range(parts):
        part = drawn[index * chunk:(index + 1) * chunk]
        blind = OUT_DIR / f"kodowanie_reczne_{size}_czesc{index + 1}.csv"
        key = OUT_DIR / f"klucz_kodowanie_reczne_{size}_czesc{index + 1}.csv"
        write_blind(blind, part)
        write_key(key, part)
        written.append({"plik_slepy": str(blind), "plik_klucza": str(key),
                        "liczebnosc": len(part)})

    ids = {claim_id(r) for r in drawn}
    pilot = set(read_ids(OUT_DIR / "probka_30.csv"))
    validation = set(read_ids(OUT_DIR / "walidacja_120.csv"))
    rejected = set(read_ids(OUT_DIR / "odrzucone_30.csv"))
    return {
        "ziarno": seed + 4,
        "podproba": len(subsample),
        "wylosowano": len(drawn),
        "czesci": written,
        "rozlaczne_z_pilotazem": not (ids & pilot),
        "rozlaczne_z_walidacja": not (ids & validation),
        "rozlaczne_z_odrzuconymi": not (ids & rejected),
        "zawiera_sie_w_podprobie_1200": ids <= set(subsample_ids),
        "czesci_rozlaczne": len(ids) == size,
    }


def draw(seed: int = SEED) -> dict[str, Any]:
    population = admitted_records()
    rng = random.Random(seed)

    # The manual samples are drawn first and on their own. Widening a later draw
    # must never move them: the pilot is already coded, and random.sample gives
    # no guarantee that the first k of a larger draw match a smaller one.
    drawn = rng.sample(population, 150)
    pilot, validation = drawn[:30], drawn[30:]

    # The assisted classification is drawn from what is left, so disjointness
    # holds by construction rather than by checking afterwards. The pilot put
    # throughput of criterion A+B+C at 50 percent with a median decision of
    # 33.6 seconds, so it runs on a subsample rather than on all 6231.
    taken = {claim_id(r) for r in drawn}
    remaining = [r for r in population if claim_id(r) not in taken]
    assisted = random.Random(seed + 2).sample(remaining, ASSISTED)

    # Withdrawn. Intra-coder reliability was to be measured by recoding thirty
    # claims from the validation sample. It is not: those 120 were coded under
    # version 2 of the codex, and a repeat under version 3 would measure the
    # effect of the revision rather than the coder's reliability, with no way to
    # separate the two afterwards. Reliability will instead come from thirty
    # claims drawn out of the 500 that the evaluation set is actually built from,
    # recoded after a day's break with the instrument that built it. That draw
    # happens once both parts are coded, not here.

    write_blind(OUT_DIR / "probka_30.csv", pilot)
    write_key(OUT_DIR / "klucz_30.csv", pilot)
    write_blind(OUT_DIR / "walidacja_120.csv", validation)
    write_key(OUT_DIR / "klucz_120.csv", validation)
    write_blind(OUT_DIR / "klasyfikacja_1200.csv", assisted)
    write_key(OUT_DIR / "klucz_1200.csv", assisted)

    def ids(records: list[dict[str, Any]]) -> set[str]:
        return {claim_id(r) for r in records}

    manifest = {
        "seed": seed,
        "populacja": len(population),
        "probka_pilotazowa": len(pilot),
        "probka_walidacyjna": len(validation),
        "powtorka_wewnatrzkodowa": "wycofana, patrz docs/decyzje.md",
        "klasyfikacja_wspomagana": len(assisted),
        "rozlaczne_pilotaz_walidacja": not (ids(pilot) & ids(validation)),
        "rozlaczne_pilotaz_klasyfikacja": not (ids(pilot) & ids(assisted)),
        "rozlaczne_walidacja_klasyfikacja": not (ids(validation) & ids(assisted)),
        "suma_bez_powtorzen": len(ids(pilot) | ids(validation) | ids(assisted)),
        "zrodlo": str(RECORDS_PATH),
        "kolumny_slepe": BLIND_COLUMNS,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--odrzucone", action="store_true",
                        help="losuje wylacznie probe odrzuconych do punktu 13")
    parser.add_argument("--reczne", action="store_true",
                        help="losuje probe do kodowania recznego z podproby 1200")
    args = parser.parse_args()

    load_config()  # fails early if the configuration is broken
    if args.reczne:
        manifest = draw_manual(args.seed)
    elif args.odrzucone:
        manifest = draw_rejected(args.seed)
    else:
        manifest = draw(args.seed)
    for key, value in manifest.items():
        print(f"  {key:26} {value}")
    print(f"\n  zapisano do {OUT_DIR}/")


if __name__ == "__main__":
    main()
