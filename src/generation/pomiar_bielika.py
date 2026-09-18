"""Measures Bielik on this machine, on prompts of the length the run will use.

    python -m src.generation.pomiar_bielika --generowan 10
    python -m src.generation.pomiar_bielika --strojenie --generowan 5

The question this answers is whether the test run is feasible here, not how
Bielik reasons. So the prompt has to be the real one: the versioned RAG verdict
template filled with five fragments actually retrieved from the corpus, not a
short synthetic question. Prompt length dominates the time to first token, and a
measurement on a toy prompt would understate the run by a wide margin.

Fragments come from dense retrieval alone, without the reranker. The reranker
changes which five fragments are chosen, not how many tokens they occupy, and
the timing depends only on the latter. Skipping it keeps the measurement from
waiting on a second set of weights.

Reported: model load time, prompt processing speed, generation speed, and the
projected wall time of an 800-generation run. The projection uses the measured
medians rather than the means, because a single slow first call would otherwise
carry the estimate.

**The context window is a correctness setting before it is a speed setting.**
Ollama defaults to 4096 tokens regardless of what the model supports, and this
model supports 32768. A retrieval prompt of ~3600 tokens plus a 512-token answer
does not fit in 4096, so the server shifts the context mid-generation and the
model loses the head of its own instruction while writing. Any variant measured
here whose prompt plus answer exceeds `num_ctx` is reporting the speed of a
computation that should not be run at all, and the sweep flags it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from src.generation.prompts import PromptTemplate, build_prompt
from src.retrieval.wyszukiwanie import Pipeline, claims, load_config

OLLAMA = "http://127.0.0.1:11434/api/chat"
MODEL = "hf.co/speakleash/Bielik-11B-v3.0-Instruct-GGUF:Q4_K_M"


def call(model: str, prompt: str, max_tokens: int, timeout: int,
         options: dict[str, Any] | None = None) -> dict[str, Any]:
    """One generation, greedy, with the counters the server reports.

    The instruction goes in the user message. No system message and no provider
    format mode, exactly as in every other model call in this project: uniform
    input is what makes the configurations comparable, and Bielik has no format
    mode to match anyway.
    """
    settings = {"temperature": 0, "num_predict": max_tokens}
    settings.update(options or {})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": settings,
    }
    request = urllib.request.Request(
        OLLAMA, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    body["_sciana_sekundy"] = time.monotonic() - started
    return body


def per_second(count: int | None, nanoseconds: int | None) -> float | None:
    if not count or not nanoseconds:
        return None
    return count / (nanoseconds / 1e9)


# Settings swept when --strojenie is given. `num_ctx` is first because it is a
# correctness setting: Ollama's default of 4096 does not hold a retrieval prompt
# plus a 512-token answer. `num_batch` is the prompt-processing batch; on Metal
# the default of 512 leaves throughput on the table.
VARIANTS: list[tuple[str, dict[str, Any]]] = [
    ("domyslny serwera",        {}),
    ("num_ctx 8192",            {"num_ctx": 8192}),
    ("num_ctx 8192 + batch 1024", {"num_ctx": 8192, "num_batch": 1024}),
    ("num_ctx 8192 + batch 2048", {"num_ctx": 8192, "num_batch": 2048}),
]

DEFAULT_CTX = 4096


def unload(model: str) -> None:
    """Drop the loaded model, and with it the prompt cache.

    Without this a sweep is worthless: every variant runs the same prompts, so
    the second variant onward reuses the KV cache built by the first and reports
    a prompt-processing rate in the tens of thousands of tokens per second. That
    is the cache being fast, not the setting, and it would make whichever variant
    ran second look best regardless of what it does.
    """
    subprocess.run(["ollama", "stop", model], capture_output=True, check=False)
    time.sleep(2)


def build_prompts(count: int, template: PromptTemplate) -> list[tuple[str, str]]:
    config = load_config()
    pipeline = Pipeline(config)
    prompts: list[tuple[str, str]] = []
    for claim_id, text in claims(Path(config["twierdzenia"]), count):
        chosen = pipeline.run(text, "gesty")
        fragments = [vars(candidate.fragment) for candidate in chosen]
        built = build_prompt(text, fragments, retrieval=True, template=template)
        prompts.append((claim_id, built.text))
    return prompts


def measure(model: str, prompts: list[tuple[str, str]], options: dict[str, Any],
            max_tokens: int, timeout: int, verbose: bool = True) -> dict[str, Any] | None:
    """One variant over all prompts. None when the model does not answer."""
    records: list[dict[str, Any]] = []
    load_seconds: list[float] = []
    for index, (claim_id, prompt) in enumerate(prompts, 1):
        try:
            body = call(model, prompt, max_tokens, timeout, options)
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"  [{index}] {claim_id}  BLAD: {type(error).__name__}: {error}")
            print("\n  Model nie odpowiedzial. Zglaszam zamiast obchodzic: "
                  "to zmienia plan przebiegu, nie kod.")
            return None
        load = (body.get("load_duration") or 0) / 1e9
        prompt_speed = per_second(body.get("prompt_eval_count"), body.get("prompt_eval_duration"))
        gen_speed = per_second(body.get("eval_count"), body.get("eval_duration"))
        load_seconds.append(load)
        records.append({
            "id_twierdzenia": claim_id,
            "znakow_promptu": len(prompt),
            "tokenow_promptu": body.get("prompt_eval_count"),
            "tokenow_odpowiedzi": body.get("eval_count"),
            "ladowanie_sekundy": round(load, 2),
            "prompt_tok_s": round(prompt_speed, 2) if prompt_speed else None,
            "generowanie_tok_s": round(gen_speed, 2) if gen_speed else None,
            "sciana_sekundy": round(body["_sciana_sekundy"], 2),
        })
        if verbose:
            print(f"  [{index:>2}] {claim_id}  prompt {body.get('prompt_eval_count'):>5} tok"
                  f"  odpowiedz {body.get('eval_count'):>4} tok"
                  f"  prompt {prompt_speed or 0:>7.1f} tok/s"
                  f"  generowanie {gen_speed or 0:>6.2f} tok/s"
                  f"  {body['_sciana_sekundy']:>6.1f} s", flush=True)

    prompt_tokens = [r["tokenow_promptu"] for r in records if r["tokenow_promptu"]]
    answer_tokens = [r["tokenow_odpowiedzi"] for r in records if r["tokenow_odpowiedzi"]]
    context = int(options.get("num_ctx", DEFAULT_CTX))
    return {
        "ustawienia": dict(options),
        "wywolania": records,
        "ladowanie_sekundy": round(max(load_seconds), 2),
        "prompt_tok_s": statistics.median(
            [r["prompt_tok_s"] for r in records if r["prompt_tok_s"]]),
        "generowanie_tok_s": statistics.median(
            [r["generowanie_tok_s"] for r in records if r["generowanie_tok_s"]]),
        "sciana_sekundy": statistics.median([r["sciana_sekundy"] for r in records]),
        "okno": context,
        # The head-room check: the longest prompt plus the answer cap has to fit,
        # otherwise the server shifts the context while the model is writing.
        "miesci_sie": max(prompt_tokens) + max_tokens <= context,
        "najdluzszy_prompt": max(prompt_tokens),
        "najdluzsza_odpowiedz": max(answer_tokens) if answer_tokens else 0,
    }


def report_one(result: dict[str, Any], runs: int, max_tokens: int) -> None:
    # Per call first, median after. Dividing the longest prompt by the median
    # rate and subtracting from the median wall time mixes a maximum with a
    # median and can hand back a negative generation time, which is what an
    # earlier version of this function did.
    prompt_seconds = statistics.median(
        [r["tokenow_promptu"] / r["prompt_tok_s"]
         for r in result["wywolania"] if r["prompt_tok_s"]])
    answer_seconds = statistics.median(
        [r["tokenow_odpowiedzi"] / r["generowanie_tok_s"]
         for r in result["wywolania"] if r["generowanie_tok_s"]])
    print(f"\n  {'ladowanie modelu':34}{result['ladowanie_sekundy']:>10.1f} s")
    print(f"  {'przetwarzanie promptu, mediana':34}{result['prompt_tok_s']:>10.1f} tok/s")
    print(f"  {'generowanie, mediana':34}{result['generowanie_tok_s']:>10.2f} tok/s")
    print(f"  {'czas jednego wywolania, mediana':34}{result['sciana_sekundy']:>10.1f} s")
    print(f"  {'  w tym przetwarzanie promptu':34}{prompt_seconds:>10.1f} s")
    print(f"  {'  w tym generowanie':34}{answer_seconds:>10.1f} s")

    projected = result["sciana_sekundy"] * runs
    print(f"\n  prognoza przebiegu testowego, {runs} generowan:  {projected / 3600:.1f} h")
    print("  Prognoza liniowa z mediany czasu wywolania; nie uwzglednia wyszukiwania,"
          "\n  rerankingu ani ponowien formatu.")
    if result["generowanie_tok_s"] < 5.0:
        print(f"\n  UWAGA: mediana generowania {result['generowanie_tok_s']:.2f} tok/s "
              f"jest ponizej progu 5 tok/s.")
    if not result["miesci_sie"]:
        print(f"\n  UWAGA: najdluzszy prompt {result['najdluzszy_prompt']} tokenow plus "
              f"limit {max_tokens} nie miesci sie w oknie {result['okno']}."
              "\n  Serwer przesuwa kontekst w trakcie generowania, wiec model traci"
              "\n  poczatek wlasnej instrukcji. To blad poprawnosci, nie tylko wydajnosci.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--generowan", type=int, default=10)
    parser.add_argument("--przebieg-testowy", type=int, default=800,
                        help="liczba generowan w przebiegu testowym, do prognozy")
    parser.add_argument("--limit-tokenow", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--strojenie", action="store_true",
                        help="przemiec warianty ustawien serwera zamiast jednego pomiaru")
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--num-batch", type=int, default=None)
    parser.add_argument("--wyjscie", type=Path,
                        default=Path("data/runs/pomiar_bielika.json"))
    args = parser.parse_args()

    generation = yaml.safe_load(Path("config/generation.yaml").read_text(encoding="utf-8"))
    template = PromptTemplate.read(generation["prompts"]["rag"])

    print(f"  model: {args.model}")
    print(f"  prompt: {template.path}, sha256 {template.sha256[:12]}")
    print(f"  buduje {args.generowan} promptow z piatkami fragmentow z korpusu...",
          flush=True)
    prompts = build_prompts(args.generowan, template)
    lengths = [len(p) for _, p in prompts]
    print(f"  dlugosc promptu w znakach: mediana {statistics.median(lengths):.0f}, "
          f"zakres {min(lengths)}-{max(lengths)}", flush=True)

    if args.strojenie:
        variants = VARIANTS
    else:
        options: dict[str, Any] = {}
        if args.num_ctx:
            options["num_ctx"] = args.num_ctx
        if args.num_batch:
            options["num_batch"] = args.num_batch
        variants = [("wybrane ustawienia" if options else "domyslny serwera", options)]

    results: list[tuple[str, dict[str, Any]]] = []
    for name, options in variants:
        print(f"\n  --- {name}: {options or 'bez zmian'} ---", flush=True)
        # Same prompts in every variant, so the cache has to go between them.
        unload(args.model)
        result = measure(args.model, prompts, options, args.limit_tokenow,
                         args.timeout, verbose=not args.strojenie)
        if result is None:
            return
        results.append((name, result))
        if args.strojenie:
            print(f"      prompt {result['prompt_tok_s']:>7.1f} tok/s"
                  f"   generowanie {result['generowanie_tok_s']:>6.2f} tok/s"
                  f"   wywolanie {result['sciana_sekundy']:>6.1f} s"
                  f"   {'miesci sie' if result['miesci_sie'] else 'PRZEPELNIA OKNO'}",
                  flush=True)

    if args.strojenie:
        print(f"\n  {'wariant':30}{'prompt':>10}{'generow.':>10}"
              f"{'wywolanie':>12}{'okno':>18}")
        for name, result in results:
            print(f"  {name:30}{result['prompt_tok_s']:>10.1f}"
                  f"{result['generowanie_tok_s']:>10.2f}{result['sciana_sekundy']:>12.1f}"
                  f"{('miesci sie' if result['miesci_sie'] else 'PRZEPELNIA'):>18}")
        best = min((r for _, r in results if r["miesci_sie"]),
                   key=lambda r: r["sciana_sekundy"], default=None)
        if best:
            name = next(n for n, r in results if r is best)
            print(f"\n  najszybszy wariant mieszczacy sie w oknie: {name}")
    else:
        report_one(results[0][1], args.przebieg_testowy, args.limit_tokenow)

    args.wyjscie.parent.mkdir(parents=True, exist_ok=True)
    args.wyjscie.write_text(json.dumps({
        "model": args.model,
        "prompt_sha256": template.sha256,
        "limit_tokenow": args.limit_tokenow,
        "warianty": [{"nazwa": n, **r} for n, r in results],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  {args.wyjscie}")


if __name__ == "__main__":
    main()
