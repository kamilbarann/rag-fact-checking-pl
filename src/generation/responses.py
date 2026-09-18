"""Model output parsing shared by every provider (spec 3.4.2)."""

import json
import re
from dataclasses import dataclass
from typing import Any


class StructuralError(ValueError):
    """An actual model answer does not meet the verdict schema."""


@dataclass(frozen=True)
class Verdict:
    werdykt: str
    uzasadnienie: str
    cytowania: list[int]
    # Present only for prompts that ask for it (verdict_rag_v2 onward): the
    # fragments the model says carry information bearing on the claim, listed
    # before it commits to a verdict. `None` means the prompt never asked, which
    # is not the same as an empty list.
    odnoszace_sie: list[int] | None = None


REQUIRED = frozenset({"werdykt", "uzasadnienie", "cytowania"})
OPTIONAL = frozenset({"odnoszace_sie"})


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise StructuralError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise StructuralError(f"Non-JSON constant: {value}")


def parse_response(text: str, *, fragment_count: int, retrieval: bool) -> Verdict:
    """Read the first balanced object, then validate it without repairing values.

    A later valid object cannot rescue the first invalid one. Braces inside
    JSON strings and escaped quotes do not terminate the object prematurely.

    `retrieval` says which configuration asked the question, because one rule
    depends on it and there is no safe default: applied to a no-retrieval
    configuration it would reject every decisive verdict, and omitted from a RAG
    configuration it would let unsupported ones through. Callers state the mode.
    """
    if type(fragment_count) is not int or not 0 <= fragment_count <= 5:
        raise ValueError("fragment_count must be between zero and five")
    if not isinstance(text, str):
        raise StructuralError("Model output must be text")
    text = re.sub(r"(?im)^\s*```(?:json)?[ \t]*$", "", text)
    start = text.find("{")
    if start < 0:
        raise StructuralError("No JSON object")
    depth, quoted, escaped = 0, False, False
    end = None
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
    if end is None:
        raise StructuralError("Unclosed JSON object")
    try:
        row = json.loads(text[start:end], object_pairs_hook=_unique_object,
                         parse_constant=_invalid_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise StructuralError("Invalid JSON") from exc
    if not REQUIRED <= set(row) or set(row) - REQUIRED - OPTIONAL:
        raise StructuralError("Expected exactly werdykt, uzasadnienie, cytowania"
                              " (optionally odnoszace_sie)")
    if not isinstance(row["werdykt"], str) or row["werdykt"] not in {
        "potwierdzone", "obalone", "nierozstrzygnięte",
    }:
        raise StructuralError("Unknown verdict")
    if not isinstance(row["uzasadnienie"], str) or not row["uzasadnienie"].strip():
        raise StructuralError("Explanation must be nonempty text")
    citations = row["cytowania"]
    if not isinstance(citations, list) or any(
        type(c) is not int or not 1 <= c <= fragment_count for c in citations
    ):
        raise StructuralError("Citations must reference supplied fragment numbers")

    bearing = row.get("odnoszace_sie")
    if bearing is not None:
        if not isinstance(bearing, list) or any(
            type(c) is not int or not 1 <= c <= fragment_count for c in bearing
        ):
            raise StructuralError("odnoszace_sie must reference supplied fragment numbers")
        # The rule the field exists for, enforced rather than requested. Without
        # a fragment bearing on the claim there is nothing to decide it against,
        # so any verdict other than abstention contradicts the answer's own first
        # line. Reported as its own message so it can be counted apart from
        # ordinary format failures.
        if not bearing and row["werdykt"] != "nierozstrzygnięte":
            raise StructuralError(
                "Empty odnoszace_sie admits only nierozstrzygnięte")
        if not set(citations) <= set(bearing):
            raise StructuralError(
                "Citations must be among the fragments said to bear on the claim")

    # A decisive verdict has to point at something. The RAG prompt's closed-world
    # rule makes the supplied fragments the only admissible ground, so
    # `potwierdzone` or `obalone` with an empty citation list is not a verdict
    # missing a reference -- it is a verdict with nothing behind it.
    #
    # Recorded as a structural error rather than rewritten into an abstention:
    # section 2.4 counts structural errors inside overall correctness and keeps
    # them out of selective accuracy, which is exactly where an unsupported
    # decisive verdict would otherwise collect credit for guessing. Turning it
    # into `nierozstrzygnięte` would instead inflate the abstention rate with
    # answers the model never meant as abstentions.
    #
    # Unlike the `odnoszace_sie` rule above, which binds only prompts that ask
    # for the field, this one is independent of the prompt version and holds for
    # every RAG configuration. It is checked last so that a prompt-specific
    # diagnosis, when one is available, is the one reported.
    #
    # No-retrieval configurations are exempt by construction: their prompt
    # supplies no numbered fragments and requires the list to stay empty, so the
    # rule would reject every decisive verdict they are capable of issuing.
    if retrieval and row["werdykt"] != "nierozstrzygnięte" and not citations:
        raise StructuralError(
            "A decisive verdict under retrieval requires at least one citation")
    return Verdict(**row)
