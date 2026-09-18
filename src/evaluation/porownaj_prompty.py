"""Sets two verdict-prompt runs side by side on the same claims.

    python -m src.evaluation.porownaj_prompty \
        --dzienniki data/runs/kontrolny-001.jsonl data/runs/kontrolny-v2-001.jsonl

Both runs must cover the same claims with the same retrieval, so that whatever
moves between them comes from the prompt. This reports what can be counted
mechanically -- the verdict distribution, the abstention rate, structural errors
and, where the prompt asks for it, how often the model named a fragment as
bearing on the claim. Whether a justification actually leads to the verdict it
was issued with is a reading, not a count, and stays with the researcher.

No metric here is an evaluation metric. These are ten claims from the pilot, run
to see whether the chain holds and how the instrument behaves; the evaluation set
does not enter and the test part does not exist yet.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

VERDICTS = ("potwierdzone", "obalone", "nierozstrzygnięte")


def read_run(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "claim":
                rows[row["id_twierdzenia"]] = row
    return rows


def bearing_list(row: dict[str, Any]) -> list[int] | None:
    """`odnoszace_sie`, from the top level or from the generation checkpoint.

    The orchestration only started lifting the field to the top level after the
    first v2 run had begun, so runs journalled before that carry it one level
    down. The value is identical either way; this reads whichever exists rather
    than reporting a field as absent when it was recorded.
    """
    if "odnoszace_sie" in row:
        return row["odnoszace_sie"]
    return (row.get("generation_checkpoint") or {}).get("odnoszace_sie")


def summary(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    counts = collections.Counter(r.get("werdykt") for r in rows.values())
    bearing = [bearing_list(r) for r in rows.values()]
    asked = [b for b in bearing if b is not None]
    return {
        "twierdzen": len(rows),
        "werdykty": counts,
        "bledy_strukturalne": sum(1 for r in rows.values() if r.get("werdykt") is None),
        "ponowienia": sum(1 for r in rows.values() if r.get("historia_prob")),
        "pyta_o_odnoszace_sie": len(asked) > 0,
        "sredni_rozmiar_odnoszace_sie": (sum(len(b) for b in asked) / len(asked)
                                         if asked else None),
        "pustych_odnoszace_sie": sum(1 for b in asked if not b),
        "sredni_rozmiar_cytowan": (sum(len(r.get("cytowania") or []) for r in rows.values())
                                   / max(1, len(rows))),
    }


def report(paths: list[Path], labels: list[str]) -> None:
    runs = [read_run(p) for p in paths]
    summaries = [summary(r) for r in runs]
    common = sorted(set.intersection(*(set(r) for r in runs)))

    print(f"\n  twierdzen wspolnych: {len(common)}")
    for label, path, data in zip(labels, paths, summaries):
        print(f"    {label:8} {path}  ({data['twierdzen']} rekordow)")

    print(f"\n  rozklad werdyktow\n  {'werdykt':22}" + "".join(f"{l:>16}" for l in labels))
    for verdict in VERDICTS:
        cells = "".join(f"{data['werdykty'][verdict]:>16}" for data in summaries)
        print(f"  {verdict:22}{cells}")
    print(f"  {'blad strukturalny':22}"
          + "".join(f"{data['bledy_strukturalne']:>16}" for data in summaries))
    print(f"  {'ponowien formatu':22}"
          + "".join(f"{data['ponowienia']:>16}" for data in summaries))

    def cell(data: dict[str, Any], key: str, fmt: str = "") -> str:
        """A value, or `nie pyta` where the prompt never asked for the field."""
        if key != "sredni_rozmiar_cytowan" and not data["pyta_o_odnoszace_sie"]:
            return f"{'nie pyta':>16}"
        value = data[key]
        return f"{value:>16{fmt}}" if value is not None else f"{'-':>16}"

    print(f"\n  {'srednio cytowan':22}"
          + "".join(cell(data, "sredni_rozmiar_cytowan", ".1f") for data in summaries))
    print(f"  {'srednio odnoszacych sie':22}"
          + "".join(cell(data, "sredni_rozmiar_odnoszace_sie", ".1f") for data in summaries))
    print(f"  {'pustych odnoszacych':22}"
          + "".join(cell(data, "pustych_odnoszace_sie") for data in summaries))

    print(f"\n  zmiany werdyktu na twierdzenie\n  {'twierdzenie':22}"
          + "".join(f"{l:>18}" for l in labels))
    changed = 0
    for claim in common:
        cells = "".join(f"{(r[claim].get('werdykt') or 'blad'):>18}" for r in runs)
        mark = ""
        values = {r[claim].get("werdykt") for r in runs}
        if len(values) > 1:
            changed += 1
            mark = "  <- zmiana"
        print(f"  {claim:22}{cells}{mark}")
    print(f"\n  werdykt zmienil sie w {changed} z {len(common)} przypadkow")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dzienniki", type=Path, nargs="+", required=True)
    parser.add_argument("--etykiety", nargs="+", default=None)
    args = parser.parse_args()
    labels = args.etykiety or [f"v{i + 1}" for i in range(len(args.dzienniki))]
    report(args.dzienniki, labels)


if __name__ == "__main__":
    main()
