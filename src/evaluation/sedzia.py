"""LLM-as-a-judge: evidential equivalence and faithfulness of justifications.

    python -m src.evaluation.sedzia --zadanie hit --config config/ewaluacja.yaml
    python -m src.evaluation.sedzia --zadanie wiernosc --config config/ewaluacja.yaml

Point 25. Two judging tasks defined in section 2.4, both run by a third-party
model so the judge is independent of every generator under evaluation.

**Fragments are judged one at a time, not five at a time.** Section 2.4 describes
the judge as receiving five fragments and returning one binary answer about
whether a hit occurred. This implementation judges each distinct fragment of the
candidate pool separately and derives every set-level number from those
judgements. The reason is that Hit@5 before reranking, Hit@5 after reranking and
Hit@20 are computed over overlapping sets of the same fragments, and the
comparison that H2 rests on is a paired test between the two Hit@5 variants.
Judging each set independently lets the same fragment count as a hit inside one
set and not inside another, purely from the judge's own variance, and that
difference would be indistinguishable from the reranker's effect -- which is the
quantity the whole comparison exists to measure. Judging the fragment once
removes the possibility. It is also cheaper: the pool of twenty contains both
top-fives, so one pass over the pool answers all three questions.

The deviation is recorded in docs/decyzje.md.

Faithfulness is judged per claim and per configuration, because there the unit
of assessment really is one justification against the set of fragments that
produced it, and no comparison across sets is involved.

Both tasks write a JSONL journal, one object per judged unit, and resume on the
pair (run id, unit id) like every other stage. Nothing here computes a metric:
this produces judgements, `src.evaluation.metryki` turns them into numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from string import Template
from typing import Any

import yaml
from dotenv import load_dotenv

from src.evaluation.klasyfikacja import Model, QuotaExhausted, _quota_kind
from src.evaluation.wejscia_sedziego import faithfulness_rows, hit_rows, load_reference_records
from src.generation.journal import digest

CONFIG_PATH = Path("config/ewaluacja.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_template(path: str | Path) -> Template:
    return Template(Path(path).read_text(encoding="utf-8"))


def block(number: int, fragment: dict[str, Any]) -> str:
    """One numbered fragment, in the same shape the generator saw it.

    The header carries the source, title, URL and the date under the label its
    `date_kind` dictates, so the judge reads what the generator read. Domains are
    absent here as everywhere: they are a researcher's label, not system input.
    """
    label = ("Data publikacji wersji" if fragment.get("date_kind") == "publikacja"
             else "Data aktualizacji strony")
    return (f"[{number}]\n"
            f"Źródło: {fragment.get('zrodlo', '')} | Tytuł: {fragment.get('tytul', '')}\n"
            f"{label}: {fragment.get('published_at', '')} | URL: {fragment.get('url', '')}\n"
            f"{fragment.get('tekst', '')}")


def parse_json(text: str) -> dict[str, Any] | None:
    """First complete JSON object in the answer, or None.

    Deliberately the same shape of leniency the generator parser uses: code
    fences are stripped, the first balanced object is taken, and a later valid
    object never rescues an earlier broken one. No provider JSON mode is used,
    here or anywhere else in the project.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    start = cleaned.find("{")
    if start < 0:
        return None
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(cleaned[start:index + 1])
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None


def done_ids(path: Path, run_id: str, expected_inputs: dict[str, str] | None = None) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id_przebiegu") == run_id and not row.get("blad"):
                identifier = row["id_jednostki"]
                if expected_inputs is not None and (
                        identifier not in expected_inputs
                        or row.get("input_sha256") != expected_inputs[identifier]):
                    raise ValueError("Judge input changed or historical input is unpinned; use a new judge run")
                if identifier in seen:
                    raise ValueError("Duplicate successful judge unit")
                seen.add(identifier)
    return seen


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def judge_input_sha256(unit: dict[str, Any], task: str, model: dict[str, Any],
                       prompt: str | Path) -> str:
    return digest({"unit": unit, "task": task, "prompt": TASKS[task][1](read_template(prompt), unit),
                   "model": model})


def judged_units(journal: str | Path, run_id: str, units: list[dict[str, Any]], *,
                 task: str, model: dict[str, Any], prompt: str | Path) -> dict[str, Any]:
    """Validate provenance and report missing units without changing a denominator."""
    expected = {unit["id_jednostki"]: judge_input_sha256(unit, task, model, prompt) for unit in units}
    if len(expected) != len(units):
        raise ValueError("Duplicate expected judge unit")
    prompt_hash = hashlib.sha256(Path(prompt).read_bytes()).hexdigest()
    current = {}
    for row in read_jsonl(Path(journal)) if Path(journal).exists() else []:
        if row.get("id_przebiegu") != run_id:
            continue
        identifier = row.get("id_jednostki")
        if identifier not in expected:
            raise ValueError("Unexpected unit in judge journal")
        if (row.get("schema_version") != 2 or row.get("zadanie") != task
                or row.get("model") != model["nazwa"] or row.get("prompt") != str(prompt)
                or row.get("prompt_sha256") != prompt_hash
                or row.get("input_sha256") != expected[identifier]):
            raise ValueError("Judge provenance mismatch or unpinned historical judge schema")
        if identifier in current and not current[identifier].get("blad"):
            raise ValueError("Duplicate successful judge unit")
        if row["id_twierdzenia"] != row["wejscie"]["id_twierdzenia"]:
            raise ValueError("Judge claim identity differs from recorded input")
        if judge_input_sha256(row["wejscie"], task, model, prompt) != expected[identifier]:
            raise ValueError("Judge recorded input does not match its checksum")
        if task == "wiernosc" and any(row.get(key) != row["wejscie"].get(key) for key in (
                "konfiguracja", "id_przebiegu_generatora")):
            raise ValueError("Judge result belongs to another generator")
        if not row.get("blad"):
            rating = row.get("ocena")
            if not isinstance(rating, dict):
                raise ValueError("Successful judge unit lacks a rating")
            if task == "hit":
                ids = {fragment["id_fragmentu"] for fragment in row["wejscie"]["fragmenty"]}
                if set(rating) != ids or any(not isinstance(value, dict)
                        or type(value.get("rownowazny")) is not bool for value in rating.values()):
                    raise ValueError("Judge ratings do not cover exactly the input fragments")
            elif faithfulness_result(rating, row["wejscie"]) is None:
                raise ValueError("Invalid faithfulness rating or citation applicability")
            raw = row.get("odpowiedz_surowa")
            answer = parse_json(raw) if isinstance(raw, str) else None
            if answer is None or TASKS[task][2](answer, row["wejscie"]) != rating:
                raise ValueError("Saved judge rating differs from the raw response")
        current[identifier] = row
    records = {identifier: row for identifier, row in current.items() if not row.get("blad")}
    missing = sorted(expected.keys() - current.keys())
    errors = sorted(identifier for identifier, row in current.items() if row.get("blad"))
    return {"records": records, "missing_ids": missing, "error_ids": errors,
            "complete": not missing and not errors}


# --------------------------------------------------------------------------- #
# hit: one unit is one (claim, fragment) pair
# --------------------------------------------------------------------------- #

def hit_units(rows: list[dict[str, Any]], batch: int) -> list[dict[str, Any]]:
    """Batches of distinct pool fragments for one claim.

    The pool of twenty is judged in batches so the judge sees several fragments
    per call, but each fragment still receives its own verdict and each appears
    in exactly one batch. Fragments are not re-judged per variant.
    """
    if type(batch) is not int or not 1 <= batch <= 5:
        raise ValueError("The judge batch size must be an integer from one to five")
    units: list[dict[str, Any]] = []
    claim_ids = set()
    for row in rows:
        if row["id_twierdzenia"] in claim_ids:
            raise ValueError("Duplicate claim in hit inputs")
        claim_ids.add(row["id_twierdzenia"])
        if not isinstance(row.get("uzasadnienie_demagoga"), str) or not row["uzasadnienie_demagoga"].strip():
            raise ValueError(f"Missing reference justification for {row['id_twierdzenia']}")
        pool = row["pula"]
        seen: dict[str, dict[str, Any]] = {}
        unique = []
        for fragment in pool:
            if fragment["id_fragmentu"] in seen:
                if seen[fragment["id_fragmentu"]] != fragment:
                    raise ValueError("Conflicting content for a repeated fragment ID")
                continue
            seen[fragment["id_fragmentu"]] = fragment
            unique.append(fragment)
        for start in range(0, len(unique), batch):
            chunk = unique[start:start + batch]
            units.append({
                "id_jednostki": f"{row['id_twierdzenia']}#{start // batch}",
                "id_twierdzenia": row["id_twierdzenia"],
                "twierdzenie": row["tekst_twierdzenia"],
                "werdykt_demagoga": row["werdykt_demagoga"],
                "uzasadnienie_demagoga": row["uzasadnienie_demagoga"],
                "fragmenty": chunk,
            })
    return units


def hit_prompt(template: Template, unit: dict[str, Any]) -> str:
    blocks = [block(i, f) for i, f in enumerate(unit["fragmenty"], 1)]
    return template.substitute(
        claim=unit["twierdzenie"],
        verdict=unit["werdykt_demagoga"],
        justification=unit["uzasadnienie_demagoga"],
        fragments="\n\n".join(blocks),
    )


def hit_result(answer: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any] | None:
    """Maps the judge's per-number answers back onto fragment identifiers.

    A missing or extra entry invalidates the whole batch rather than being
    patched: a judgement silently attached to the wrong fragment would corrupt
    every metric downstream and leave no trace.
    """
    ratings = answer.get("oceny")
    if not isinstance(ratings, list) or len(ratings) != len(unit["fragmenty"]):
        return None
    out: dict[str, Any] = {}
    for rating in ratings:
        if not isinstance(rating, dict):
            return None
        number = rating.get("numer")
        if type(number) is not int or not 1 <= number <= len(unit["fragmenty"]):
            return None
        equivalent = rating.get("rownowazny")
        if not isinstance(equivalent, bool):
            return None
        fragment = unit["fragmenty"][number - 1]
        out[fragment["id_fragmentu"]] = {
            "rownowazny": equivalent,
            "uwaga": str(rating.get("uwaga", ""))[:300],
        }
    if len(out) != len(unit["fragmenty"]):
        return None
    return out


# --------------------------------------------------------------------------- #
# faithfulness: one unit is one generated justification
# --------------------------------------------------------------------------- #

def faithfulness_units(rows: list[dict[str, Any]], run_id: str) -> list[dict[str, Any]]:
    """One unit per RAG answer that actually produced a verdict.

    Structural errors carry no justification to assess, so they are not units
    here. They are counted in the verdict metrics instead, where their absence
    of a verdict is exactly the information wanted.
    """
    units = []
    for row in rows:
        if row.get("status", "ok") != "ok":
            continue
        if row.get("werdykt") is None or not row.get("uzasadnienie"):
            continue
        units.append({
            "id_jednostki": f"{run_id}:{row['id_twierdzenia']}",
            "id_twierdzenia": row["id_twierdzenia"],
            "konfiguracja": run_id,
            "twierdzenie": row["tekst_twierdzenia"],
            "werdykt": row["werdykt"],
            "uzasadnienie": row["uzasadnienie"],
            "fragmenty": row["fragmenty"],
            "cytowania": row["cytowania"],
            "cytowane_id_fragmentow": row["cytowane_id_fragmentow"],
            "odwzorowanie_numerow": row["odwzorowanie_numerow"],
            "id_przebiegu_generatora": row["id_przebiegu_generatora"],
        })
    return units


def faithfulness_prompt(template: Template, unit: dict[str, Any]) -> str:
    blocks = [block(i, f) for i, f in enumerate(unit["fragmenty"], 1)]
    return template.substitute(
        claim=unit["twierdzenie"],
        verdict=unit["werdykt"],
        justification=(unit["uzasadnienie"] + "\n\nPole cytowania odpowiedzi systemu "
                       "(numery fragmentów): " + json.dumps(unit["cytowania"])),
        fragments="\n\n".join(blocks) or "(Nie przekazano fragmentów.)",
    )


def faithfulness_result(answer: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any] | None:
    grounded = answer.get("bez_tresci_nieuzrodlowionych")
    citations = answer.get("cytowania_poprawne")
    if not isinstance(grounded, bool):
        return None
    if citations is not None and not isinstance(citations, bool):
        return None
    if "cytowania_poprawne" not in answer or (
            "cytowania" in unit and bool(unit["cytowania"]) != (citations is not None)):
        return None
    return {
        "bez_tresci_nieuzrodlowionych": grounded,
        # None is a valid answer and means the justification cited nothing, so
        # the aspect does not apply. It is not the same as a failed citation and
        # the metric keeps it out of that denominator.
        "cytowania_poprawne": citations,
        "uwaga": str(answer.get("uwaga", ""))[:300],
    }


TASKS = {
    "hit": (hit_units, hit_prompt, hit_result),
    "wiernosc": (faithfulness_units, faithfulness_prompt, faithfulness_result),
}


def run(config: dict[str, Any], task: str, limit: int | None = None) -> None:
    if config.get("czesc") == "testowa" and not config.get("konfiguracja_zamrozona"):
        raise ValueError("Judge execution on the test part is forbidden before configuration freeze")
    load_dotenv()
    spec = config["zadania"][task]
    run_id = spec["id_przebiegu"]
    journal = Path(spec["dziennik"])
    template = read_template(spec["prompt"])
    reference = load_reference_records(config)
    if task == "hit":
        rows = hit_rows(spec["wejscie"], reference)
        units = hit_units(rows, int(spec["fragmentow_na_wywolanie"]))
    else:
        units = []
        for name in spec["konfiguracje"]:
            source = config["konfiguracje"][name]
            rows = faithfulness_rows(source["dziennik"], source["id_przebiegu"],
                                     source["dowody"], reference, name)
            units.extend(faithfulness_units(rows, name))
    build = TASKS[task][1]
    fingerprints = {unit["id_jednostki"]: judge_input_sha256(unit, task, config["sedzia"], spec["prompt"])
                    for unit in units}
    if len(fingerprints) != len(units):
        raise ValueError("Judge units must have unique permanent identifiers")
    already = judged_units(journal, run_id, units, task=task,
                           model=config["sedzia"], prompt=spec["prompt"])["records"]
    todo = [u for u in units if u["id_jednostki"] not in already]
    if limit:
        todo = todo[:limit]

    print(f"  zadanie {task}, przebieg {run_id}, model {config['sedzia']['nazwa']}")
    print(f"  jednostek: {len(units)}, gotowych: {len(already)}, do zrobienia: {len(todo)}\n",
          flush=True)

    model = Model(config["sedzia"]) if todo else None
    journal.parent.mkdir(parents=True, exist_ok=True)
    read = TASKS[task][2]
    for index, unit in enumerate(todo, 1):
        prompt = build(template, unit)
        record: dict[str, Any] = {
            "schema_version": 2,
            "zadanie": task,
            "id_przebiegu": run_id,
            "id_jednostki": unit["id_jednostki"],
            "id_twierdzenia": unit["id_twierdzenia"],
            "model": config["sedzia"]["nazwa"],
            "prompt": spec["prompt"],
            "prompt_sha256": hashlib.sha256(Path(spec["prompt"]).read_bytes()).hexdigest(),
            "input_sha256": fingerprints[unit["id_jednostki"]],
            "wejscie": unit,
        }
        for field in ("konfiguracja", "id_przebiegu_generatora"):
            if field in unit:
                record[field] = unit[field]
        try:
            text, usage = model.ask(prompt)
        except Exception as error:
            kind = _quota_kind(error)
            if kind == "dzienny":
                print("\n  limit dzienny dostawcy wyczerpany, przebieg zatrzymany czysto")
                raise QuotaExhausted from None
            if kind == "chwilowy":
                time.sleep(float(config.get("odstep_po_limicie", 30)))
            record["blad"] = f"{type(error).__name__}: {error}"
            _append(journal, record)
            continue

        record["odpowiedz_surowa"] = text
        record["tokeny"] = usage
        answer = parse_json(text)
        parsed = read(answer, unit) if answer else None
        if parsed is None:
            record["blad"] = "format"
        else:
            record["ocena"] = parsed
        _append(journal, record)
        if index % 20 == 0:
            print(f"  {index}/{len(todo)}", flush=True)
        time.sleep(float(config.get("odstep_sekund", 0.2)))

    print(f"\n  {journal}")


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--zadanie", choices=sorted(TASKS), required=True)
    parser.add_argument("--limit", type=int, default=None, help="proba dymna")
    args = parser.parse_args()
    try:
        run(load_config(args.config), args.zadanie, args.limit)
    except QuotaExhausted:
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
