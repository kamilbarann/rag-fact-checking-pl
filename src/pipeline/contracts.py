"""The seven evidence fields stay unchanged; diagnostics use a separate trace."""

from __future__ import annotations

import copy
import math
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol

from src.generation.adapters import TransportError
from src.generation.prompts import EvidenceFragment


class RetrievalContractError(ValueError):
    """Missing or inconsistent diagnostics must never become fabricated scores."""


def normalize_query(claim: str) -> str:
    """The claim text as retrieval sees it, defined once for every caller.

    It lives on the contract because two sides depend on it agreeing exactly:
    the orchestration builds the query from the claim, and the evidence file is
    addressed by the hash of that query. A second implementation drifting by one
    space would miss every claim in the file rather than fail visibly.
    """
    return " ".join(unicodedata.normalize("NFC", claim).split())


@dataclass
class RetrievalTrace:
    candidates: list[dict[str, Any]] | None = None
    selected: list[dict[str, Any]] | None = None
    timings_ms: dict[str, float | None] = field(default_factory=lambda: {
        "kodowanie": None, "wyszukiwanie": None, "reranking": None,
    })
    last_stage: str = "wyszukiwanie"
    active_stage: str | None = field(default=None, init=False)
    clock: Callable[[], float] = field(default=time.perf_counter, repr=False)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Measure one real stage, including failures; synchronize GPU upstream."""
        if self.active_stage is not None or stage not in self.timings_ms or self.timings_ms[stage] is not None:
            raise RetrievalContractError(f"Unknown or repeated timing stage: {stage}")
        self.last_stage = stage
        self.active_stage = stage
        started = self.clock()
        try:
            yield
        finally:
            self.timings_ms[stage] = (self.clock() - started) * 1000
            self.active_stage = None

    def validate(self, fragments: list[dict[str, Any]]) -> None:
        if not isinstance(fragments, list) or len(fragments) > 5:
            raise RetrievalContractError("Retrieval must return a list of at most five fragments")
        fragment_ids = []
        for row in fragments:
            if not isinstance(row, dict):
                raise RetrievalContractError("Fragments must be mappings")
            fragment = EvidenceFragment.from_mapping(row)
            fragment.validate()
            fragment_ids.append(fragment.chunk_id)
        candidate_ids = self._scores(self.candidates, "ocena_kosinusowa", 20)
        selected_ids = self._scores(self.selected, "ocena_rerankera", 5)
        if selected_ids != fragment_ids or not set(selected_ids) <= set(candidate_ids):
            raise RetrievalContractError("Selected scores must match returned evidence, in the same order")
        if set(self.timings_ms) != {"kodowanie", "wyszukiwanie", "reranking"} or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in self.timings_ms.values()
        ):
            raise RetrievalContractError("All three retrieval stage timings are required")

    @staticmethod
    def _scores(rows: Any, score_key: str, limit: int) -> list[str]:
        if not isinstance(rows, list) or len(rows) > limit:
            raise RetrievalContractError(f"Missing or oversized {score_key} list")
        identifiers = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"id_fragmentu", score_key}:
                raise RetrievalContractError(f"Scores require id_fragmentu and {score_key}")
            identifier, score = row["id_fragmentu"], row[score_key]
            if not isinstance(identifier, str) or not identifier.strip():
                raise RetrievalContractError("Score identifiers must be nonempty strings")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise RetrievalContractError("Scores must be finite numbers, never placeholders")
            identifiers.append(identifier)
        if len(identifiers) != len(set(identifiers)):
            raise RetrievalContractError("Duplicate scored fragment id")
        return identifiers

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({"kandydaci": self.candidates, "po_rerankingu": self.selected,
                              "czasy_ms": self.timings_ms})


class Retrieve(Protocol):
    def __call__(self, query: str, *, trace: RetrievalTrace) -> list[dict[str, Any]]: ...


def unconnected_retrieval(query: str, *, trace: RetrievalTrace) -> list[dict[str, Any]]:
    """Fail explicitly until point 20 is connected; do not simulate an empty corpus."""
    raise TransportError("Retrieval is not connected; inject the point-20 adapter", retryable=False)
