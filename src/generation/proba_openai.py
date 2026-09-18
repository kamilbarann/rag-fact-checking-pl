"""One live OpenAI call, then a cost and time projection for the test run.

    uv run python -m src.generation.proba_openai --config config/generation_g_rag.yaml

Exactly one paid call is made. Its purpose is not to see whether the model
answers well -- that is what the test run is for -- but to establish three facts
that decide whether the configuration can exist at all:

1. **Temperature zero is accepted.** The study protocol fixes greedy decoding at
   temperature zero, and section 2.4 makes identical decoding a condition of
   comparability between configurations. A provider that rejects the parameter,
   or silently ignores it, does not yield a configuration comparable with
   Bielik; it yields a different experiment. The adapter never drops a parameter
   after an error, so a refusal surfaces here as an HTTP error rather than as a
   quietly altered run.
2. **The answer parses under the same rules as every other generator.** No
   provider JSON mode, no schema, no tools: the study protocol excludes them because
   Bielik has no equivalent, and using them would invalidate the comparison of
   format-error rates.
3. **The token bill is what the projection assumes.** `usage` from a real call
   on a real prompt is the only honest basis for a cost estimate.

The projection reuses the prompt-length distribution of the control run, which
is the only set of real prompts this project has: the evaluation set is still
being coded by hand. Ten pilot claims are a small basis and the report says so;
they are a better basis than a guessed token count.

Cost is reported in tokens as well as in dollars, because the token counts stay
true when the price list changes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.generation.adapters import create_adapter
from src.generation.config import load_config
from src.generation.prompts import PromptTemplate, build_prompt
from src.generation.responses import StructuralError, parse_response

# developers.openai.com/api/docs/models/gpt-5.6-terra, checked 2026-09-08.
# Dollars per million tokens. A price list is not a measurement: it is recorded
# here with its date so a later reader can tell a stale price from a wrong sum.
CENNIK_USD_ZA_MILION = {"gpt-5.6-terra": (2.0, 12.0)}


def read_claims(journal: Path) -> list[dict[str, Any]]:
    return [row for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()
            for row in [json.loads(line)] if row.get("record_type") == "claim"]


def no_retrieval_prompts(claims: list[dict[str, Any]], template: Path) -> list[int]:
    """Character lengths of the no-retrieval prompt for the same claims.

    Built rather than read: no no-retrieval run exists yet, and the length is a
    deterministic function of the claim text and the template.
    """
    built = PromptTemplate.read(template)
    return [len(build_prompt(row["twierdzenie"], [], retrieval=False, template=built).text)
            for row in claims]


def projekcja(nazwa: str, prompt_chars: list[int], answer_chars: list[int],
              znakow_na_token: float, twierdzen: int, cena: tuple[float, float],
              sekund_na_wywolanie: float) -> dict[str, Any]:
    """Tokens, dollars and wall time for one configuration over `twierdzen` claims.

    Both token counts are medians scaled to the claim count rather than sums of a
    sample, because the sample is ten claims and the target is four hundred.
    """
    wejscie = statistics.median(prompt_chars) / znakow_na_token
    wyjscie = statistics.median(answer_chars) / znakow_na_token
    tokenow_we, tokenow_wy = wejscie * twierdzen, wyjscie * twierdzen
    koszt = tokenow_we / 1e6 * cena[0] + tokenow_wy / 1e6 * cena[1]
    return {"konfiguracja": nazwa, "twierdzen": twierdzen,
            "prompt_znakow_mediana": statistics.median(prompt_chars),
            "tokenow_wejscia": round(tokenow_we), "tokenow_wyjscia": round(tokenow_wy),
            "koszt_usd": koszt, "sekund": sekund_na_wywolanie * twierdzen}


def report(config_path: Path, journal: Path, twierdzen: int) -> dict[str, Any]:
    load_dotenv()
    config = load_config(config_path)
    model = config["models"][config["model_profile"]]
    claims = read_claims(journal)
    if not claims:
        raise ValueError(f"No claim records in {journal}")

    # The median-length prompt, so the measured ratio is not taken from an outlier.
    with_prompt = sorted((row for row in claims if row.get("prompt")), key=lambda r: len(r["prompt"]))
    probe = with_prompt[len(with_prompt) // 2]
    adapter = create_adapter(config)
    body = adapter.request_body([{"role": "user", "content": probe["prompt"]}])
    print(f"  model            {model['model']}  ({model['provider']})")
    print(f"  twierdzenie      {probe['id_twierdzenia']}")
    print(f"  wyslane parametry: " + ", ".join(f"{k}={body[k]}" for k in sorted(body) if k != "messages"))

    started = time.perf_counter()
    reply = adapter.send(body)
    elapsed = time.perf_counter() - started
    usage = reply.raw_response.get("usage", {})
    wejscia, wyjscia = usage.get("prompt_tokens"), usage.get("completion_tokens")
    rozumowania = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")

    print(f"\n  HTTP 200, {elapsed:.2f} s")
    print(f"  temperatura przyjeta: tak (zadanie z temperature={body['temperature']} nie zostalo odrzucone)")
    print(f"  tokeny           wejscie {wejscia}  wyjscie {wyjscia}  rozumowanie {rozumowania}")
    znakow_na_token = len(probe["prompt"]) / wejscia
    print(f"  znakow na token  {znakow_na_token:.2f}  ({len(probe['prompt'])} znakow promptu)")

    try:
        verdict = parse_response(reply.text, fragment_count=5, retrieval=config["retrieval"])
        print(f"  parsowanie       ok, werdykt {verdict.werdykt}, cytowania {verdict.cytowania}")
    except StructuralError as exc:
        print(f"  parsowanie       BLAD STRUKTURALNY: {exc}")

    cena = CENNIK_USD_ZA_MILION.get(model["model"])
    if cena is None:
        raise ValueError(f"No recorded price for {model['model']}")
    prompt_chars = [len(row["prompt"]) for row in claims if row.get("prompt")]
    answer_chars = [len(row["odpowiedz_surowa"] or "") for row in claims if row.get("odpowiedz_surowa")]
    bez_retrievalu = no_retrieval_prompts(claims, Path(config["prompts"]["no_retrieval"]))

    rzuty = [
        projekcja("G-RAG", prompt_chars, answer_chars, znakow_na_token, twierdzen, cena, elapsed),
        projekcja("G-LLM", bez_retrievalu, answer_chars, znakow_na_token, twierdzen, cena, elapsed),
    ]
    print(f"\n  projekcja na {twierdzen} twierdzen, ceny {cena[0]}/{cena[1]} USD za milion:")
    print(f"  {'konfiguracja':14}{'prompt zn.':>12}{'tok. we':>12}{'tok. wy':>10}{'koszt USD':>12}{'czas':>12}")
    for r in rzuty:
        czas = f"{r['sekund'] / 60:.0f} min" if r["sekund"] < 5400 else f"{r['sekund'] / 3600:.1f} h"
        print(f"  {r['konfiguracja']:14}{r['prompt_znakow_mediana']:>12.0f}{r['tokenow_wejscia']:>12}"
              f"{r['tokenow_wyjscia']:>10}{r['koszt_usd']:>12.2f}{czas:>12}")
    laczny = sum(r["koszt_usd"] for r in rzuty)
    print(f"  {'razem':14}{'':>12}{'':>12}{'':>10}{laczny:>12.2f}")
    return {"znakow_na_token": znakow_na_token, "sekund_wywolania": elapsed,
            "usage": usage, "projekcje": rzuty, "koszt_usd_razem": laczny}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/generation_g_rag.yaml"))
    parser.add_argument("--dziennik", type=Path, default=Path("data/runs/kontrolny-001.jsonl"))
    parser.add_argument("--twierdzen", type=int, default=400)
    args = parser.parse_args()
    report(args.config, args.dziennik, args.twierdzen)


if __name__ == "__main__":
    main()
