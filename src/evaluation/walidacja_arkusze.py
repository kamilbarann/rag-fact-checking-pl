"""Blind coding sheets for the manual judge validation, plus the sampling record.

    uv run python -m src.evaluation.walidacja_arkusze --katalog data/runs/walidacja-reczna-20260913

Sampling is the one written in `config/walidacja_sedziego.yaml` and nothing
else: `random.Random(seed).sample` over permanent ids sorted beforehand, without
replacement, thirty claims with all twenty of their pairs for H2, fifteen
responses per RAG configuration for faithfulness. The plan file is read, never
written; `config/` and `prompts/` are covered by the freeze checksums.

The judge journals are the only place the inputs survive in one piece, so they
are the source here. Every record is projected onto an explicit whitelist the
moment it is parsed, and `ocena`, `blad`, `odpowiedz_surowa` and `tokeny` never
leave that function. Three things could otherwise carry a rating into a sheet
and each is closed deliberately:

* a column, closed by the whitelist and by a final scan of every written cell;
* the row order, closed by sorting on permanent identifiers alone, which for
  H2 also hides the retrieval rank the plan lists under `hidden`;
* the file name, closed by naming files after the task only.

Generator identity is `hidden` for faithfulness in the same plan, so the unit id
is an opaque digest and the configuration goes to a separate key file, to be
joined after the coding is finished.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
from pathlib import Path

import yaml

PLAN_PATH = Path("config/walidacja_sedziego.yaml")
HIT_JOURNAL = Path("data/runs/sedzia-hit-testowy-001.jsonl")
FAITH_JOURNAL = Path("data/runs/sedzia-wiernosc-testowy-001.jsonl")

# Anything the judge produced. Never read, never written, asserted absent.
JUDGE_FIELDS = ("ocena", "blad", "odpowiedz_surowa", "tokeny")

HIT_FIELDS = ["id_jednostki", "id_twierdzenia", "id_fragmentu", "twierdzenie",
              "uzasadnienie_demagoga", "tekst_fragmentu", "rownowazny_kamil"]
FAITH_FIELDS = ["id_jednostki", "twierdzenie", "werdykt", "uzasadnienie", "cytowania",
                "fragmenty_tekst", "bez_tresci_nieuzrodlowionych_kamil",
                "cytowania_poprawne_kamil"]


def packed(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_inputs_only(path: Path, task: str) -> list[dict]:
    """Parse a judge journal and keep the model input alone.

    The projection happens here so no caller can reach a rating even by
    accident; `rated` records only the presence of one, which the faithfulness
    frame needs in order to drop the unit the judge failed on.
    """
    kept = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            source = record["wejscie"]
            item = {
                "id_jednostki": record["id_jednostki"],
                "id_twierdzenia": record["id_twierdzenia"],
                "twierdzenie": source["twierdzenie"],
                "rated": "ocena" in record,
                "fragmenty": [{"id_fragmentu": f["id_fragmentu"], "tekst": f["tekst"]}
                              for f in source["fragmenty"]],
            }
            if task == "hit":
                item["uzasadnienie_demagoga"] = source["uzasadnienie_demagoga"]
            else:
                # `cytowania` is the list the judge was handed, read from the
                # response field rather than guessed from the text, so the human
                # coder judges the second aspect on the same data. It is not on
                # the plan's hidden list.
                item.update(konfiguracja=record["konfiguracja"],
                            id_przebiegu_generatora=record["id_przebiegu_generatora"],
                            werdykt=source["werdykt"], uzasadnienie=source["uzasadnienie"],
                            cytowania=source["cytowania"])
            kept.append(item)
    return kept


def hit_sheet(plan: dict, records: list[dict]) -> tuple[list[dict], dict]:
    spec = plan["hit"]
    pairs: dict[str, dict[str, dict]] = {}
    for item in records:
        claim = pairs.setdefault(item["id_twierdzenia"], {})
        for fragment in item["fragmenty"]:
            claim[fragment["id_fragmentu"]] = {**fragment, "twierdzenie": item["twierdzenie"],
                                               "uzasadnienie_demagoga": item["uzasadnienie_demagoga"]}
    sizes = {claim: len(f) for claim, f in pairs.items()}
    if set(sizes.values()) != {spec["all_candidates_per_claim"]}:
        raise ValueError(f"Kazde twierdzenie ma miec {spec['all_candidates_per_claim']} par, "
                         f"a rozklad to {sorted(set(sizes.values()))}")
    if len(pairs) != plan["expected_claims"]:
        raise ValueError(f"Populacja liczy {len(pairs)} twierdzen zamiast {plan['expected_claims']}")

    frame = sorted(pairs)                                   # ordering: sorted_permanent_ids
    chosen = random.Random(spec["seed"]).sample(frame, spec["claims"])
    rows = []
    for claim in chosen:
        for fragment_id in sorted(pairs[claim]):            # hides the retrieval rank
            fragment = pairs[claim][fragment_id]
            rows.append({
                "id_jednostki": packed([claim, fragment_id]),
                "id_twierdzenia": claim,
                "id_fragmentu": fragment_id,
                "twierdzenie": fragment["twierdzenie"],
                "uzasadnienie_demagoga": fragment["uzasadnienie_demagoga"],
                "tekst_fragmentu": fragment["tekst"],
                "rownowazny_kamil": "",
            })
    rows.sort(key=lambda row: row["id_jednostki"])
    if len(rows) != spec["expected_pairs"]:
        raise ValueError(f"Wylosowano {len(rows)} par zamiast {spec['expected_pairs']}")
    manifest = {"jednostka_losowania": spec["sampling_unit"],
                "jednostka_oceny": spec["scoring_unit"],
                "ziarno": spec["seed"], "populacja_twierdzen": len(frame),
                "wylosowanych_twierdzen": len(chosen), "par": len(rows),
                "frame_sha256": hashlib.sha256(packed(frame).encode()).hexdigest(),
                "kolejnosc_losowania": chosen,
                "wylosowane_twierdzenia_posortowane": sorted(chosen)}
    return rows, manifest


def faithfulness_sheet(plan: dict, records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    spec = plan["faithfulness"]
    # A unit the judge failed on carries no rating to agree with, so it cannot
    # enter the frame. This drops it on the absence of a rating, never on its value.
    eligible = [r for r in records if r["rated"]]
    dropped = [r["id_jednostki"] for r in records if not r["rated"]]

    by_unit, key, rows, frames = {}, [], [], {}
    for item in eligible:
        opaque = "review-" + hashlib.sha256(
            packed([item["id_przebiegu_generatora"], item["id_twierdzenia"]]).encode()).hexdigest()
        by_unit[opaque] = item
        key.append({"id_jednostki": opaque, "id_twierdzenia": item["id_twierdzenia"],
                    "id_przebiegu_generatora": item["id_przebiegu_generatora"],
                    "konfiguracja": item["konfiguracja"]})

    unexpected = {k["konfiguracja"] for k in key} - set(spec["configurations"])
    if unexpected:
        raise ValueError(f"Nieoczekiwana konfiguracja w populacji: {sorted(unexpected)}")

    chosen_ids = []
    for name, settings in spec["configurations"].items():
        frame = sorted((k for k in key if k["konfiguracja"] == name),
                       key=lambda k: (k["id_przebiegu_generatora"], k["id_twierdzenia"]))
        chosen = random.Random(settings["seed"]).sample(frame, min(settings["responses"], len(frame)))
        chosen_ids.extend(k["id_jednostki"] for k in chosen)
        frames[name] = {"populacja": len(frame), "wylosowano": len(chosen),
                        "zadano": settings["responses"], "ziarno": settings["seed"],
                        "niedobor": len(frame) < settings["responses"],
                        "frame_sha256": hashlib.sha256(packed(frame).encode()).hexdigest(),
                        "kolejnosc_losowania": [k["id_jednostki"] for k in chosen]}

    for opaque in chosen_ids:
        item = by_unit[opaque]
        numbered = "\n\n".join(f"[{i}] {f['tekst']}" for i, f in enumerate(item["fragmenty"], 1))
        rows.append({"id_jednostki": opaque, "twierdzenie": item["twierdzenie"],
                     "werdykt": item["werdykt"], "uzasadnienie": item["uzasadnienie"],
                     # packed, so an empty list reads as [] and not as a blank cell
                     "cytowania": packed(item["cytowania"]),
                     "fragmenty_tekst": numbered,
                     "bez_tresci_nieuzrodlowionych_kamil": "",
                     "cytowania_poprawne_kamil": ""})
    rows.sort(key=lambda row: row["id_jednostki"])          # opaque id, so blind to configuration
    selected = {r["id_jednostki"] for r in rows}
    manifest = {"jednostka_losowania": spec["sampling_unit"], "niezalezne_losowania": True,
                "wykluczone_bez_oceny_sedziego": dropped,
                "populacja_po_wykluczeniu": len(eligible),
                "ramy": frames, "wylosowane_posortowane": sorted(selected)}
    return rows, [k for k in key if k["id_jednostki"] in selected], manifest


def assert_no_ratings(rows: list[dict], journal: Path, fields: list[str]) -> None:
    """Every written cell against everything the judge wrote, verbatim."""
    forbidden = set()
    with journal.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            for field in JUDGE_FIELDS:
                if field in record:
                    forbidden.add(packed(record[field]))
    cells = {str(value) for row in rows for value in row.values()}
    leaked = cells & forbidden
    if leaked:
        raise AssertionError(f"Ocena sedziego trafila do arkusza: {sorted(leaked)[:3]}")
    if any(set(row) != set(fields) for row in rows):
        raise AssertionError("Arkusz ma inne kolumny niz zadeklarowane")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"{path} istnieje; nie nadpisuje kodowania")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--katalog", type=Path, required=True)
    args = parser.parse_args()

    plan = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    if plan["acceptance"]["status"] != "approved":
        raise SystemExit("Protokol akceptacji sedziego nie jest zatwierdzony")

    hit_records = read_inputs_only(HIT_JOURNAL, "hit")
    faith_records = read_inputs_only(FAITH_JOURNAL, "wiernosc")
    hit_rows, hit_manifest = hit_sheet(plan, hit_records)
    faith_rows, faith_key, faith_manifest = faithfulness_sheet(plan, faith_records)

    assert_no_ratings(hit_rows, HIT_JOURNAL, HIT_FIELDS)
    assert_no_ratings(faith_rows, FAITH_JOURNAL, FAITH_FIELDS)

    hit_csv = args.katalog / "arkusz_hit.csv"
    faith_csv = args.katalog / "arkusz_wiernosc.csv"
    write_csv(hit_csv, hit_rows, HIT_FIELDS)
    write_csv(faith_csv, faith_rows, FAITH_FIELDS)

    key_path = args.katalog / "klucz_wiernosc_po_kodowaniu.jsonl"
    with key_path.open("x", encoding="utf-8") as handle:
        for item in sorted(faith_key, key=lambda k: k["id_jednostki"]):
            handle.write(packed(item) + "\n")

    record = {
        "cel": "reczna walidacja sedziego, zapis losowania do zalacznika pracy",
        "plan": str(PLAN_PATH), "plan_sha256": sha256_file(PLAN_PATH),
        "zamrozenie": plan["freeze_manifest"],
        "generator": plan["generator"], "rng": plan["rng"],
        "kolejnosc": plan["ordering"], "losowanie_ze_zwracaniem": plan["sampling_replacement"],
        "python": platform.python_version(),
        "zrodla": {str(HIT_JOURNAL): sha256_file(HIT_JOURNAL),
                   str(FAITH_JOURNAL): sha256_file(FAITH_JOURNAL)},
        "hit": hit_manifest, "wiernosc": faith_manifest,
        "arkusze": {str(hit_csv): {"sha256": sha256_file(hit_csv), "wierszy": len(hit_rows)},
                    str(faith_csv): {"sha256": sha256_file(faith_csv), "wierszy": len(faith_rows)}},
        "ukryte_w_arkuszach": {"hit": plan["hit"]["hidden"], "wiernosc": plan["faithfulness"]["hidden"]},
        "oceny_sedziego_w_arkuszach": False,
        "wybor_zalezal_od_ocen_sedziego": False,
        "zmiany": [{
            "data": "2026-09-14",
            "arkusz": "arkusz_wiernosc.csv",
            "zmiana": "dodana kolumna cytowania, wypelniona lista z pola odpowiedzi generatora "
                      "w postaci, w jakiej otrzymal ja sedzia; pusta lista zapisana jako []",
            "powod": "drugi aspekt wiernosci dotyczy zgodnosci wskazanych identyfikatorow "
                     "z fragmentami wspierajacymi werdykt, a sekcja 3.5 stanowi, ze sedzia "
                     "dostal liste odczytana z pola odpowiedzi, nie odgadywana z tekstu; bez "
                     "tej kolumny oceniajacy czlowiek i sedzia pracowaliby na roznych danych",
            "zaslepienie": "pole cytowania nie nalezy do listy hidden planu walidacji, ktora "
                           "obejmuje judge_rating i generator_identity",
            "proba": "bez zmian, te same ziarna i te same jednostki; arkusz_hit.csv bajtowo "
                     "identyczny, klucz identyczny, w arkuszu wiernosci zmieniona wylacznie "
                     "nowa kolumna",
        }],
    }
    (args.katalog / "zapis_losowania.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"  {hit_csv}: {len(hit_rows)} wierszy")
    print(f"  {faith_csv}: {len(faith_rows)} wierszy")
    print(f"  {key_path}: {len(faith_key)} pozycji klucza")
    print(f"  {args.katalog / 'zapis_losowania.json'}")


if __name__ == "__main__":
    main()
