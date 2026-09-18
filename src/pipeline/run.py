"""Point 24: orchestrate injected retrieval and generation, persist every claim.

    uv run python -m src.pipeline.run --config config/pipeline.yaml

The CLI deliberately leaves retrieval unconnected. A caller connects point 20
by constructing Pipeline(config, retrieve=its_adapter); this module never
imports a retrieval implementation, an index or an evaluation module.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from src.generation.adapters import ModelAdapter, TransportError
from src.generation.config import load_config as load_generation_config
from src.generation.journal import digest
from src.generation.verdict import VerdictGenerator, utc_now
from src.pipeline.config import load_config, validate_config
from src.pipeline.contracts import (RetrievalContractError, RetrievalTrace, Retrieve,
                                    normalize_query, unconnected_retrieval)
from src.pipeline.journal import RunJournal


def read_claims(path: str | Path) -> Iterator[tuple[str, str]]:
    """Read only id and text, never forward research labels to retrieval."""
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                yield row["id_twierdzenia"], row["tekst_twierdzenia"]
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid claim input at line {number}") from exc


class Pipeline:
    def __init__(self, config: dict[str, Any], *, retrieve: Retrieve = unconnected_retrieval,
                 adapter: ModelAdapter | None = None, clock: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.config = validate_config(config)
        self.retrieve, self.clock = retrieve, clock
        generation_config = load_generation_config(config["generation_config"])
        # The orchestrator owns run identity, retrieval mode and the only journal.
        generation_config.update(run_id=config["run_id"], journal=config["journal"],
                                 retrieval=config["retrieval"]["enabled"])
        self.generator = VerdictGenerator(generation_config, adapter=adapter, sleep=sleep)
        self.model = generation_config["models"][generation_config["model_profile"]]
        self.mode = "rag" if generation_config["retrieval"] else "no_retrieval"
        template = self.generator.templates[self.mode]
        self.prompt_version, self.prompt_sha256 = Path(template.path).stem, template.sha256
        root = Path(__file__).resolve().parents[2]
        sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for directory in (root / "src/pipeline", root / "src/generation")
                   for p in sorted(directory.glob("*.py"))}
        claims_path = Path(config["claims_file"])
        header = {"record_type": "run", "schema_version": 1,
                  "id_przebiegu": config["run_id"], "nazwa_konfiguracji": config["configuration_name"],
                  "config": self.config, "generation_config": generation_config,
                  "corpus": self.config["corpus"], "source_sha256": sources,
                  "wersja_kodu": digest(sources),
                  "claims_sha256": hashlib.sha256(claims_path.read_bytes()).hexdigest() if claims_path.exists() else None,
                  "prompts": self.generator.journal.header["prompts"]}
        self.journal = RunJournal(config["journal"], header)

    def run(self, claims: Iterable[tuple[str, str]]) -> Iterator[dict[str, Any]]:
        for claim_id, text in claims:
            yield self.process(claim_id, text)

    def process(self, claim_id: str, claim: str) -> dict[str, Any]:
        if not isinstance(claim_id, str) or not claim_id.strip() or not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim id and text must be nonempty strings")
        input_hash = digest({"id": claim_id, "text": claim})
        with self.journal.transaction():
            previous = self.journal.get(self.config["run_id"], claim_id)
            if previous and previous["input_sha256"] != input_hash:
                raise ValueError("Claim text changed under the same run/claim key")
            if previous and previous["zamkniety"]:
                return previous
            history = copy.deepcopy(previous["historia_prob"]) if previous else []
            if previous:
                history.append({k: copy.deepcopy(v) for k, v in previous.items() if k != "historia_prob"})
            query = normalize_query(claim)
            row: dict[str, Any] = {
                "record_type": "claim", "schema_version": 1,
                "id_przebiegu": self.config["run_id"], "id_twierdzenia": claim_id,
                "nazwa_konfiguracji": self.config["configuration_name"],
                "model": self.model["model"], "dostawca": self.model["provider"],
                "wersja_promptu": self.prompt_version, "prompt_sha256": self.prompt_sha256,
                "input_sha256": input_hash, "twierdzenie_wejsciowe": claim, "twierdzenie": query,
                "kandydaci": None, "wybrane": {"po_rerankingu": None},
                "odwzorowanie_numerow": {}, "prompt": None, "odpowiedz_surowa": None,
                "werdykt": None, "uzasadnienie": None, "cytowania": None,
                "status": "in_progress", "blad": None, "bledy_generowania": [],
                "zamkniety": False, "do_ponowienia": True, "uwzglednic_w_metrykach": False,
                "czasy_ms": {"kodowanie": None, "wyszukiwanie": None, "reranking": None,
                              "generowanie": None, "razem": None},
                "pomiar_zakonczony": False, "started_at": utc_now(), "finished_at": None,
                "numer_proby": len(history) + 1, "historia_prob": history,
                "generation_checkpoint": copy.deepcopy(previous.get("generation_checkpoint")) if previous else None,
                "wznowiono_generowanie": bool(previous and previous.get("generation_checkpoint")),
                "generation_reused": False,
            }
            started = self.clock()
            generation_started = None
            trace = RetrievalTrace(clock=self.clock)
            stage = "wyszukiwanie" if self.config["retrieval"]["enabled"] else "generowanie"

            def checkpoint() -> None:
                snapshot = trace.snapshot()
                try:
                    json.dumps(snapshot, allow_nan=False)
                except (ValueError, TypeError):
                    # Invalid backend values must not prevent the error record
                    # from being persisted or masquerade as legitimate scores.
                    row["niepoprawna_diagnostyka_wyszukiwania"] = repr(snapshot)
                    snapshot["kandydaci"], snapshot["po_rerankingu"] = None, None
                for key in ("kodowanie", "wyszukiwanie", "reranking"):
                    value = snapshot["czasy_ms"].get(key)
                    row["czasy_ms"][key] = value if type(value) in (int, float) and math.isfinite(value) else None
                if generation_started is not None:
                    row["czasy_ms"]["generowanie"] = (self.clock() - generation_started) * 1000
                row["czasy_ms"]["razem"] = (self.clock() - started) * 1000
                row["kandydaci"] = snapshot["kandydaci"]
                row["wybrane"]["po_rerankingu"] = snapshot["po_rerankingu"]
                self.journal.save(row)

            def generation_checkpoint(result: dict[str, Any]) -> None:
                row["generation_checkpoint"] = copy.deepcopy(result)
                row["prompt"] = result["prompt"]
                row["odwzorowanie_numerow"] = result["odwzorowanie_numerow"]
                texts = [a["response_text"] for a in result["attempts"] if "response_text" in a]
                row["odpowiedz_surowa"] = texts[-1] if texts else None
                row["bledy_generowania"] = [
                    {"proba": a["number"], "rodzaj": a["status"], "powod": a["error"]}
                    for a in result["attempts"] if "error" in a
                ]
                # `odnoszace_sie` is present only for prompts that ask for it
                # (verdict_rag_v2 onward) and is None otherwise, which is not the
                # same as an empty list. It is lifted to the top level because
                # the metric layer reads rows, not checkpoints.
                for key in ("werdykt", "uzasadnienie", "cytowania", "odnoszace_sie"):
                    row[key] = result.get(key)
                if result["status"] in {"ok", "structural_error", "transport_error"}:
                    row["status"] = result["status"]
                    row["zamkniety"] = result["status"] in {"ok", "structural_error"}
                    row["uwzglednic_w_metrykach"] = row["zamkniety"]
                    row["do_ponowienia"] = not row["zamkniety"]
                    row.update(finished_at=utc_now(), pomiar_zakonczony=True)
                    if result["status"] != "ok":
                        row["blad"] = {"rodzaj": result["status"], "etap": "generowanie",
                                       "powod": result["attempts"][-1]["error"]}
                checkpoint()

            checkpoint()
            try:
                if self.config["retrieval"]["enabled"]:
                    retrieval_started = self.clock()
                    fragments = self.retrieve(query, trace=trace)
                    retrieval_elapsed_ms = (self.clock() - retrieval_started) * 1000
                    trace.validate(fragments)
                    if sum(trace.timings_ms.values()) > retrieval_elapsed_ms + 1:
                        raise RetrievalContractError("Stage timings exceed the observed retrieval call duration")
                else:
                    fragments = []
                    trace.candidates, trace.selected = [], []
                    trace.timings_ms = dict.fromkeys(trace.timings_ms, 0.0)
                checkpoint()  # All twenty scores survive a failure during generation.
                stage = "generowanie"
                generation_started = self.clock()
                prior_generation = row["generation_checkpoint"]
                row["generation_reused"] = bool(prior_generation and prior_generation["status"] in {
                    "ok", "structural_error",
                })
                generated = self.generator.generate_record(claim_id, query, fragments,
                    previous=prior_generation, checkpoint=generation_checkpoint)
                if not row["pomiar_zakonczony"]:
                    generation_checkpoint(generated)
                return copy.deepcopy(row)
            except TransportError as exc:
                if row["zamkniety"]:
                    raise
                row.update(status="transport_error", blad={"rodzaj": "transport_error",
                           "etap": trace.last_stage if stage == "wyszukiwanie" else stage,
                           "powod": str(exc), "retryable_automatycznie": exc.retryable})
            except BaseException as exc:
                # Preserve completed claims and all available diagnostics, then
                # stop on interruption/programming errors rather than making a verdict.
                if row["zamkniety"]:
                    # A durable verdict remains complete even if the caller is
                    # interrupted just before the generator returns it.
                    raise
                kind = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "pipeline_error"
                row.update(status=kind, blad={"rodzaj": kind, "etap": stage,
                           "powod": f"{type(exc).__name__}: {exc}"},
                           finished_at=utc_now(), pomiar_zakonczony=True)
                checkpoint()
                raise
            row.update(finished_at=utc_now(), pomiar_zakonczony=True)
            checkpoint()
            return copy.deepcopy(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    pipeline = Pipeline(config)
    for record in pipeline.run(read_claims(config["claims_file"])):
        print(f"{record['id_twierdzenia']}: {record['status']}", flush=True)


if __name__ == "__main__":
    main()
