"""Generate and journal a verdict from evidence already selected upstream.

No retrieval, reranking, index access or evaluation labels are involved here.
"""

from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.generation.adapters import ModelAdapter, TransportError, create_adapter
from src.generation.config import validate_config
from src.generation.journal import GenerationJournal, digest
from src.generation.prompts import BuiltPrompt, EvidenceFragment, PromptTemplate, build_prompt
from src.generation.responses import StructuralError, parse_response


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VerdictGenerator:
    def __init__(self, config: dict[str, Any], *, adapter: ModelAdapter | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.config = validate_config(config)
        self.sleep = sleep
        self.templates = {name: PromptTemplate.read(path) for name, path in self.config["prompts"].items()}
        # The same reminder is sent to all models, not tailored to their error.
        self.repair = self.templates["repair"].text.strip()
        if not self.repair:
            raise ValueError("Repair prompt must not be empty")
        self.adapter = adapter
        source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(Path(__file__).parent.glob("*.py"))}
        header = {"record_type": "run", "id_przebiegu": self.config["run_id"],
                  "config": self.config, "source_sha256": source_hashes,
                  "prompts": {name: asdict(template) for name, template in self.templates.items()}}
        self.journal = GenerationJournal(self.config["journal"], header)

    def generate(self, claim_id: str, claim: str,
                 fragments: Sequence[EvidenceFragment | Mapping[str, Any]] = ()) -> dict[str, Any]:
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_id must be nonempty text")
        mode = "rag" if self.config["retrieval"] else "no_retrieval"
        built = build_prompt(claim, fragments, retrieval=self.config["retrieval"], template=self.templates[mode])
        input_hash = digest({"prompt": built.text, "citation_map": built.citation_map})
        return self.journal.record(claim_id, input_hash,
                                   lambda previous: self._generate(claim_id, claim, built, input_hash, previous))

    def generate_record(self, claim_id: str, claim: str,
                        fragments: Sequence[EvidenceFragment | Mapping[str, Any]] = (), *,
                        previous: dict[str, Any] | None = None,
                        checkpoint: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """Let the orchestrator own persistence, without a second claim journal.

        A checkpoint retains the first bad answer even if the process dies
        during its repair. Resumption must not change the evidence or give
        the model another structural repair.
        """
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_id must be nonempty text")
        mode = "rag" if self.config["retrieval"] else "no_retrieval"
        built = build_prompt(claim, fragments, retrieval=self.config["retrieval"], template=self.templates[mode])
        input_hash = digest({"prompt": built.text, "citation_map": built.citation_map})
        if previous:
            if (previous["id_twierdzenia"] != claim_id or previous["id_przebiegu"] != self.config["run_id"]
                    or previous["input_sha256"] != input_hash):
                raise ValueError("Cannot resume generation with changed claim/evidence/run")
            if previous["status"] in {"ok", "structural_error"}:
                return copy.deepcopy(previous)
        return self._generate(claim_id, claim, built, input_hash, previous, checkpoint)

    def _generate(self, claim_id: str, claim: str, built: BuiltPrompt, input_hash: str,
                  previous: dict[str, Any] | None,
                  checkpoint: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        # Lazy initialization permits offline reading of a completed journal.
        if self.adapter is None:
            self.adapter = create_adapter(self.config)
        result: dict[str, Any] = {
            "record_type": "claim", "id_przebiegu": self.config["run_id"],
            "id_twierdzenia": claim_id, "twierdzenie": claim, "input_sha256": input_hash,
            "odwzorowanie_numerow": built.citation_map, "prompt": built.text,
            "prompt_version": built.template.path, "prompt_sha256": built.template.sha256,
            "started_at": previous["started_at"] if previous else utc_now(),
            "attempts": copy.deepcopy(previous["attempts"]) if previous else [],
            "werdykt": None, "uzasadnienie": None, "cytowania": None,
        }
        state = previous.get("resume_state") if previous else None
        messages = copy.deepcopy(state["messages"]) if state else [{"role": "user", "content": built.text}]
        repair_round = state["repair_round"] if state else 0
        transport = self.config["transport"]

        def save() -> None:
            if checkpoint:
                snapshot = copy.deepcopy(result)
                snapshot.setdefault("status", "in_progress")
                snapshot.setdefault("resume_state", {"messages": copy.deepcopy(messages),
                                                      "repair_round": repair_round})
                checkpoint(snapshot)

        save()
        while True:
            body = self.adapter.request_body(messages)
            reply = None
            for transport_attempt in range(transport["max_attempts"]):
                started, clock = utc_now(), time.monotonic()
                attempt = {"number": len(result["attempts"]) + 1, "repair_round": repair_round,
                           "request": copy.deepcopy(body), "started_at": started}
                try:
                    reply = self.adapter.send(body)
                except TransportError as exc:
                    attempt.update(status="transport_error", error=str(exc), retryable=exc.retryable,
                                   http_status=exc.status_code, retry_after_seconds=exc.retry_after,
                                   elapsed_ms=round((time.monotonic() - clock) * 1000, 3))
                    result["attempts"].append(attempt)
                    if not exc.retryable or transport_attempt + 1 == transport["max_attempts"]:
                        result.update(status="transport_error", finished_at=utc_now(),
                                      resume_state={"messages": messages, "repair_round": repair_round})
                        save()
                        return result
                    delay = min(transport["max_delay_seconds"],
                                transport["initial_delay_seconds"] * 2**transport_attempt)
                    # A provider-requested pause takes precedence over the local backoff cap.
                    delay = max(delay, exc.retry_after or 0)
                    attempt["sleep_seconds"] = delay
                    save()
                    self.sleep(delay)
                    continue
                attempt.update(raw_response=reply.raw_response, response_text=reply.text,
                               request_id=reply.request_id,
                               elapsed_ms=round((time.monotonic() - clock) * 1000, 3))
                result["attempts"].append(attempt)
                break
            assert reply is not None
            try:
                verdict = parse_response(reply.text, fragment_count=len(built.citation_map),
                                         retrieval=self.config["retrieval"])
            except StructuralError as exc:
                attempt.update(status="structural_error", error=str(exc))
                if repair_round == self.config["generation"]["structural_retries"]:
                    result.update(status="structural_error", finished_at=utc_now())
                    save()
                    return result
                messages.extend([{"role": "assistant", "content": reply.text},
                                 {"role": "user", "content": self.repair}])
                repair_round += 1
                save()
            else:
                attempt["status"] = "ok"
                result.update(asdict(verdict), status="ok", finished_at=utc_now())
                save()
                return result
