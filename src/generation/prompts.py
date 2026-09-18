"""Format the ordered retrieval result; never select, rank or truncate evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from string import Template
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit


class PromptInputError(ValueError):
    """Reject the whole call when the inter-layer contract is broken."""


@dataclass(frozen=True)
class EvidenceFragment:
    chunk_id: str
    text: str
    source: str
    title: str
    published_at: str
    date_kind: str
    url: str

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> EvidenceFragment:
        """Use existing corpus field names at the retrieval boundary.

        Additional retrieval diagnostics are ignored, never used for selection.
        No corpus/index/ML imports are needed to construct a prompt.
        """
        try:
            return cls(row["id_fragmentu"], row["tekst"], row["zrodlo"], row["tytul"],
                       row["published_at"], row["date_kind"], row["url"])
        except KeyError as exc:
            raise PromptInputError(f"Missing fragment field: {exc.args[0]}") from exc

    def validate(self) -> None:
        for name, value in vars(self).items():
            if not isinstance(value, str) or not value.strip():
                raise PromptInputError(f"Fragment {name} must be a nonempty string")
        try:
            if date.fromisoformat(self.published_at).isoformat() != self.published_at:
                raise ValueError
        except ValueError as exc:
            raise PromptInputError("Fragment date must be YYYY-MM-DD") from exc
        if self.date_kind not in {"publikacja", "aktualizacja"}:
            raise PromptInputError("Unknown date_kind")
        if urlsplit(self.url).scheme not in {"http", "https"} or not urlsplit(self.url).netloc:
            raise PromptInputError("Fragment url must be absolute HTTP(S)")


@dataclass(frozen=True)
class PromptTemplate:
    path: str
    text: str
    sha256: str

    @classmethod
    def read(cls, path: str | Path) -> PromptTemplate:
        raw = Path(path).read_bytes()
        return cls(str(path), raw.decode("utf-8"), hashlib.sha256(raw).hexdigest())


@dataclass(frozen=True)
class BuiltPrompt:
    text: str
    citation_map: dict[str, str]
    template: PromptTemplate


def build_prompt(claim: str, fragments: Sequence[EvidenceFragment | Mapping[str, Any]],
                 *, retrieval: bool, template: PromptTemplate) -> BuiltPrompt:
    if not isinstance(claim, str) or not claim.strip():
        raise PromptInputError("Claim must be a nonempty string")
    if not retrieval and fragments:
        raise PromptInputError("No-retrieval mode received evidence; it cannot silently discard it")
    if len(fragments) > 5:
        raise PromptInputError("Retrieval must supply at most five fragments; selection belongs upstream")
    evidence = [f if isinstance(f, EvidenceFragment) else EvidenceFragment.from_mapping(f)
                for f in fragments]
    blocks, citation_map = [], {}
    for number, fragment in enumerate(evidence, 1):
        fragment.validate()
        label = "Data publikacji wersji" if fragment.date_kind == "publikacja" else "Data aktualizacji strony"
        blocks.append(f"[{number}]\nŹródło: {fragment.source} | Tytuł: {fragment.title}\n"
                      f"{label}: {fragment.published_at} | URL: {fragment.url}\n{fragment.text}")
        citation_map[str(number)] = fragment.chunk_id
    expected = {"claim", "fragments"} if retrieval else {"claim"}
    parsed = Template(template.text)
    if not parsed.is_valid() or set(parsed.get_identifiers()) != expected:
        raise PromptInputError(f"Prompt placeholders must be {sorted(expected)}")
    text = parsed.substitute(claim=json.dumps(claim, ensure_ascii=False),
                             fragments="\n\n".join(blocks) or "(Nie przekazano fragmentów.)")
    return BuiltPrompt(text, citation_map, template)
