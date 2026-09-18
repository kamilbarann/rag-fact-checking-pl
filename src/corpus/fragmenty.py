"""Splits corpus documents into the retrieval unit (spec 3.2.2).

    python -m src.corpus.fragmenty

512 tokens with a 64-token overlap, measured with the bge-m3 tokenizer rather
than by counting characters, because only that measure matches the model's
actual input limit. The split respects natural boundaries: sections first, then
paragraphs, and sentences only when a single paragraph is longer than the
window. A hard cut inside a sentence is the last resort.

The fragment carries the document's publication date. The header built from it
is shown with the fragment and passed to the generator, but it is deliberately
not part of the embedded text: it is the same few words on every fragment of a
document and would blur the vectors it was meant to describe.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml
from transformers import AutoTokenizer

CONFIG_PATH = Path("config/fragmenty.yaml")
OUT_PATH = Path("data/corpus/fragmenty.jsonl")

# A heading line: short, no closing punctuation. clean_wikitext writes headings
# on their own line, and the gov extractor keeps them the same way.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Fragment:
    id_fragmentu: str
    id_dokumentu: str
    pozycja: int
    tekst: str
    tokenow: int
    naglowek_sekcji: str | None
    # Inherited from the document so the fragment can be shown, cited and dated
    # without a second lookup (docs/format_dokumentu.md).
    tytul: str
    url: str
    zrodlo: str
    published_at: str
    date_kind: str = "publikacja"
    domeny: list[str] = field(default_factory=list)
    warstwa: str = "pierwotna"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def fragment_id(document_id: str, position: int) -> str:
    """Human-readable and stable: source, a short document digest, position.

    Derived from the document id, so re-running the split reproduces the same
    identifiers, and legible enough to be found in a log by eye (spec 3.2.2).
    """
    source, _, digest = document_id.partition(":")
    return f"{source}-{digest[:12]}-{position:04d}"


DATE_LABEL = {"publikacja": "Data publikacji wersji",
              "aktualizacja": "Data aktualizacji strony"}


def header(fragment: Fragment) -> str:
    """The header shown with a fragment and passed to the generator.

    Built from metadata, never stored inside the fragment text. Section 3.2.1
    requires the date to travel with every fragment, so that the reader of a
    verdict can tell how old the evidence is. The label says which kind of date
    it is: an update date is informative for that purpose, but must never be
    presented as a publication date.
    """
    label = DATE_LABEL[fragment.date_kind]
    return (f"Źródło: {fragment.zrodlo} | Tytuł: {fragment.tytul}\n"
            f"{label}: {fragment.published_at} | URL: {fragment.url}")


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """Sections by heading, as the first natural boundary (spec 3.2.2)."""
    sections: list[tuple[str | None, str]] = []
    heading: str | None = None
    buffer: list[str] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        # A heading is a short line with no sentence-ending punctuation.
        if "\n" not in block and len(block) < 90 and not block.endswith((".", "!", "?", ":")):
            if buffer:
                sections.append((heading, "\n\n".join(buffer)))
                buffer = []
            heading = block
            continue
        buffer.append(block)
    if buffer:
        sections.append((heading, "\n\n".join(buffer)))
    return sections or [(None, text)]


def pieces(text: str, tokenizer: Any, size: int) -> Iterator[list[int]]:
    """Token runs no longer than the window, cut on the softest boundary available.

    Paragraphs first; a paragraph that does not fit is cut on sentence
    boundaries; a sentence that still does not fit is cut mid-sentence, which in
    practice happens only to table-like lines.
    """
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        ids = tokenizer(paragraph, add_special_tokens=False)["input_ids"]
        if len(ids) <= size:
            yield ids
            continue
        for sentence in SENTENCE_END.split(paragraph):
            ids = tokenizer(sentence, add_special_tokens=False)["input_ids"]
            if len(ids) <= size:
                yield ids
            else:
                for start in range(0, len(ids), size):
                    yield ids[start:start + size]


def chunk_section(
    text: str, tokenizer: Any, size: int, overlap: int, minimum: int
) -> list[str]:
    """Pack the pieces of one section into windows with the configured overlap."""
    windows: list[list[int]] = []
    current: list[int] = []
    for piece in pieces(text, tokenizer, size):
        if current and len(current) + len(piece) > size:
            windows.append(current)
            # The overlap carries the tail of the previous window forward, so a
            # statement split across the boundary stays readable in one of them.
            current = current[-overlap:] if overlap else []
        current.extend(piece)
    if current:
        windows.append(current)

    # A trailing scrap joins the window before it rather than becoming a
    # fragment too short to mean anything on its own (spec 3.2.2).
    if len(windows) > 1 and len(windows[-1]) < minimum:
        tail = windows.pop()
        windows[-1] = (windows[-1] + tail[overlap:])[:size + minimum]
    return [tokenizer.decode(window) for window in windows]


def merge_short_sections(
    sections: list[tuple[str | None, str]], tokenizer: Any, minimum: int
) -> list[tuple[str | None, str]]:
    """Fold a section below the threshold into its neighbour, within one document.

    A fragment of a dozen tokens reaches a high cosine similarity to almost
    anything, because it has no content to dilute its vector -- the thin slice
    surfaced an eleven-token line as the second hit for a claim it had nothing
    to do with. Such fragments poison Hit@5 in a way reranking cannot repair,
    since the reranker only reorders what retrieval already returned.

    Merging never crosses a document boundary: two documents joined into one
    fragment could not be cited, and the header would name only one of them.
    A document that is short in its entirety stays a single short fragment.
    """
    def length(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    merged: list[list[Any]] = []
    for heading, body in sections:
        # A heading whose section is folded forward stays in the text, so the
        # words are not lost with the boundary.
        text = f"{heading}\n{body}" if heading and merged else body
        if merged and length(merged[-1][1]) < minimum:
            merged[-1][1] = f"{merged[-1][1]}\n\n{text}"
            continue
        merged.append([heading, body])
    # The last section can still be short; fold it backwards.
    while len(merged) > 1 and length(merged[-1][1]) < minimum:
        tail = merged.pop()
        head = f"{tail[0]}\n" if tail[0] else ""
        merged[-1][1] = f"{merged[-1][1]}\n\n{head}{tail[1]}"
    return [(heading, body) for heading, body in merged]


def split_document(
    document: dict[str, Any], tokenizer: Any, config: dict[str, Any]
) -> list[Fragment]:
    size = int(config["rozmiar_tokenow"])
    overlap = int(config["zakladka_tokenow"])
    minimum = int(config["min_tokenow"])

    fragments: list[Fragment] = []
    sections = merge_short_sections(split_sections(document["text"]), tokenizer, minimum)
    for heading, body in sections:
        for text in chunk_section(body, tokenizer, size, overlap, minimum):
            text = text.strip()
            if not text:
                continue
            position = len(fragments)
            fragments.append(Fragment(
                id_fragmentu=fragment_id(document["id"], position),
                id_dokumentu=document["id"],
                pozycja=position,
                tekst=text,
                tokenow=len(tokenizer(text, add_special_tokens=False)["input_ids"]),
                naglowek_sekcji=heading,
                tytul=document["title"],
                url=document["url"],
                zrodlo=document["source"],
                published_at=document["published_at"],
                date_kind=document["date_kind"],
                domeny=document["domains"],
                warstwa="wtorna" if document["source"] == "wikipedia" else "pierwotna",
            ))
    return fragments


def document_files(config: dict[str, Any]) -> list[Path]:
    return [Path(p) for p in config["pliki_dokumentow"] if Path(p).exists()]


def cmd_build(config: dict[str, Any], out_path: Path | None = None) -> None:
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizator"])
    out_path = out_path or OUT_PATH
    counts: dict[str, int] = {}
    tokens: dict[str, int] = {}
    total = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for path in document_files(config):
            documents = 0
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    document = json.loads(line)
                    documents += 1
                    for fragment in split_document(document, tokenizer, config):
                        source = fragment.zrodlo
                        counts[source] = counts.get(source, 0) + 1
                        tokens[source] = tokens.get(source, 0) + fragment.tokenow
                        total += 1
                        out.write(json.dumps(asdict(fragment), ensure_ascii=False) + "\n")
            print(f"  {path.name:34} {documents:>7} dokumentow", flush=True)

    print(f"\n  {'zrodlo':12}{'fragmentow':>12}{'sr. tokenow':>14}")
    for source in sorted(counts):
        print(f"  {source:12}{counts[source]:>12}{tokens[source]/counts[source]:>14.0f}")
    print(f"  {'RAZEM':12}{total:>12}")
    print(f"\n  {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--pliki", nargs="*", default=None,
                        help="dokumenty do posegmentowania zamiast tych z konfiguracji")
    parser.add_argument("--wyjscie", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.pliki:
        config = {**config, "pliki_dokumentow": args.pliki}
    cmd_build(config, args.wyjscie)


if __name__ == "__main__":
    main()
