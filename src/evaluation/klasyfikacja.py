"""Assisted classification of claims against criterion A+B+C (codex section 8).

    python -m src.evaluation.klasyfikacja

Runs the versioned prompt over the 1200-claim subsample and the 120-claim
validation sample. The validation sample is classified because Cohen's kappa
compares the model's labels with the researcher's coding of the same claims.
Only the researcher's labels ever enter the evaluation set.

Three project rules shape the call and are not negotiable per run:

* the instruction goes in the user message, never in a system message, because
  models treat a system message differently and uniform input is what makes the
  configurations comparable;
* no provider JSON mode, because Bielik has no equivalent and using one would
  invalidate the comparison of models on format errors;
* the journal is JSONL, one object per claim, and the pair (run id, claim id)
  identifies a record, so an interrupted run resumes instead of restarting.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.evaluation.koder import NO_DOMAIN, outcome

CONFIG_PATH = Path("config/klasyfikacja.yaml")

FIELDS = ("A", "domena", "B", "C1", "C2", "C3", "C4", "uwaga")
CRITERION = {"tak", "nie", "graniczne"}
SIGNAL = {"0", "1", "?"}
DOMAINS = {
    "zdrowie_publiczne", "bezpieczenstwo_panstwa", "procesy_wyborcze",
    "nadzor_finansowy", "instytucje_europejskie", "ratownictwo_kryzysowe",
    "ekologia_regulacyjna", NO_DOMAIN,
}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_claims(paths: list[str]) -> list[tuple[str, str]]:
    """Claims from every input file, de-duplicated, in a fixed order."""
    seen: dict[str, str] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                seen.setdefault(row["id_twierdzenia"], row["tekst_twierdzenia"])
    return sorted(seen.items())


def done_ids(path: Path, run_id: str) -> set[str]:
    """Claims already journalled for this run; the pair identifies the record."""
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id_przebiegu") == run_id and not row.get("blad"):
                done.add(row["id_twierdzenia"])
    return done


def parse_answer(text: str) -> tuple[dict[str, str] | None, str | None]:
    """Read the eight-line answer. No provider JSON mode, so this parses text.

    A malformed answer is journalled as a format error rather than repaired:
    the rate of such errors is itself a reported result.
    """
    values: dict[str, str] = {}
    for line in text.splitlines():
        name, separator, value = line.partition(":")
        name = name.strip().strip("`*").strip()
        if separator and name in FIELDS:
            values[name] = value.strip().strip("`").strip()

    missing = [f for f in FIELDS if f not in values and f != "uwaga"]
    if missing:
        return None, f"brak pol: {missing}"
    if values["A"] not in CRITERION or values["B"] not in CRITERION:
        return None, f"nieznana wartosc A/B: {values['A']!r}/{values['B']!r}"
    for signal in ("C1", "C2", "C3", "C4"):
        if values[signal] not in SIGNAL:
            return None, f"nieznana wartosc {signal}: {values[signal]!r}"
    if values["domena"] not in DOMAINS:
        return None, f"nieznana domena: {values['domena']!r}"
    values.setdefault("uwaga", "")
    return values, None


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is gone; continuing would only fill the
    journal with error records for every remaining claim."""


def _quota_kind(error: Exception) -> str | None:
    """Tell a per-day quota from a per-minute one, by the quota id in the error."""
    text = str(error)
    if "RESOURCE_EXHAUSTED" not in text and "429" not in text:
        return None
    return "dzienny" if "PerDay" in text else "chwilowy"


class Model:
    """One provider behind one call. The instruction never becomes a system message."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        provider = spec["dostawca"]
        if provider == "anthropic":
            import anthropic
            # Checked once, before the loop. Without this the run would spend
            # five retries per claim on 1320 claims failing the same way.
            key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not key.strip():
                raise SystemExit(
                    "ANTHROPIC_API_KEY jest pusty w .env; uzupelnij go przed przebiegiem"
                )
            self.client = anthropic.Anthropic(api_key=key)
        elif provider == "google":
            from google import genai
            key = os.environ.get("GOOGLE_API_KEY", "")
            if not key.strip():
                raise SystemExit(
                    "GOOGLE_API_KEY jest pusty w .env; uzupelnij go przed przebiegiem"
                )
            # With no timeout a hung connection blocks the whole run for good:
            # observed at claim 185 of 500, the process sitting at zero CPU with
            # no retry, because a call that never returns never raises and so
            # never reaches the retry loop below. The value is milliseconds.
            self.client = genai.Client(
                api_key=key,
                http_options={"timeout": int(spec.get("limit_czasu_sekund", 180)) * 1000},
            )
        else:
            raise SystemExit(f"nieobslugiwany dostawca: {provider}")

    def ask(self, prompt: str) -> tuple[str, dict[str, int]]:
        if self.spec["dostawca"] == "google":
            return self._ask_google(prompt)
        # No temperature: the installed SDK (anthropic 1.4.0) no longer exposes
        # it on the Messages API, and the only knob left, output_config.format,
        # is the provider JSON mode excluded by the study protocol. The parameter is
        # dropped rather than faked, and the difference between the two SDKs is
        # deliberate rather than an oversight.
        response = self.client.messages.create(
            model=self.spec["nazwa"],
            max_tokens=int(self.spec["max_tokenow"]),
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = {"wejscie": response.usage.input_tokens,
                 "wyjscie": response.usage.output_tokens}
        return text, usage


def _google_ask(self: "Model", prompt: str) -> tuple[str, dict[str, int]]:
    """One Gemini call. The instruction is the message, not a system instruction.

    `system_instruction` and `response_mime_type` both exist on this SDK and
    both are deliberately unused: the study protocol forbids instructions as a
    system message and forbids provider format-forcing modes, because Bielik has
    no equivalent of either and the comparison of models would stop being fair.
    Temperature is available here, so the greedy setting adopted for the study is
    honoured, unlike on the Anthropic SDK installed alongside it.
    """
    from google.genai import types

    response = self.client.models.generate_content(
        model=self.spec["nazwa"],
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=float(self.spec["temperatura"]),
            max_output_tokens=int(self.spec["max_tokenow"]),
        ),
    )
    usage = getattr(response, "usage_metadata", None)
    tokens = {
        "wejscie": getattr(usage, "prompt_token_count", 0) or 0,
        "wyjscie": getattr(usage, "candidates_token_count", 0) or 0,
        "rozumowanie": getattr(usage, "thoughts_token_count", 0) or 0,
    }
    return (response.text or ""), tokens


Model._ask_google = _google_ask


def run(config: dict[str, Any], limit: int | None = None) -> None:
    load_dotenv()
    instruction = Path(config["prompt"]).read_text(encoding="utf-8")
    claims = read_claims(config["wejscie"])
    journal = Path(config["dziennik"])
    journal.parent.mkdir(parents=True, exist_ok=True)
    run_id = config["id_przebiegu"]

    already = done_ids(journal, run_id)
    todo = [(cid, text) for cid, text in claims if cid not in already]
    if limit:
        todo = todo[:limit]
    print(f"  twierdzen: {len(claims)}, zrobionych: {len(already)}, do zrobienia: {len(todo)}",
          flush=True)

    model = Model(config["model"])
    errors = 0
    stopped = False
    with journal.open("a", encoding="utf-8") as out:
      try:
        for index, (claim_id, text) in enumerate(todo, 1):
            prompt = f"{instruction}\n\n---\n\nTwierdzenie do sklasyfikowania:\n\n{text}\n"
            started = time.monotonic()
            answer, usage, failure = "", {}, None
            for attempt in range(int(config["ponowienia"])):
                try:
                    answer, usage = model.ask(prompt)
                    failure = None
                    break
                except Exception as error:
                    failure = f"{type(error).__name__}: {error}"
                    kind = _quota_kind(error)
                    if kind == "dzienny":
                        print(f"\n  limit dzienny dostawcy wyczerpany po {index - 1} "
                              f"twierdzeniach tego przebiegu; przebieg konczy sie czysto,"
                              f" wznow go, gdy limit sie odnowi", flush=True)
                        raise QuotaExhausted from None
                    # A per-minute quota clears on its own; wait longer than the
                    # usual backoff rather than spending a retry on it.
                    time.sleep(60 if kind == "chwilowy" else min(30, 2 ** attempt))
            values, problem = (None, failure) if failure and not answer else parse_answer(answer)

            record: dict[str, Any] = {
                "id_przebiegu": run_id,
                "id_twierdzenia": claim_id,
                "model": config["model"]["nazwa"],
                "prompt": config["prompt"],
                "sekundy": round(time.monotonic() - started, 2),
                "tokeny": usage,
                "surowa_odpowiedz": answer,
            }
            if values is None:
                errors += 1
                record["blad"] = problem
            else:
                signals = [values[s] for s in ("C1", "C2", "C3", "C4")]
                record.update(values)
                record["wynik"] = outcome(values["A"], values["B"], signals)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if index % 25 == 0:
                print(f"    {index}/{len(todo)}  bledow: {errors}", flush=True)
            time.sleep(float(config["odstep_sekund"]))
      except QuotaExhausted:
        stopped = True

    if stopped:
        print("  przebieg zatrzymany na limicie dziennym, wznawialny bez strat")
    print(f"\n  bledow formatu/wywolania w tym przebiegu: {errors}")
    print(f"  {journal}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=None, help="proba dymna")
    args = parser.parse_args()
    run(load_config(args.config), args.limit)


if __name__ == "__main__":
    main()
