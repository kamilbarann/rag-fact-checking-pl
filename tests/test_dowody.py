"""The evidence file: one retrieval per claim, replayed by every configuration.

What these tests protect is a comparison, not a feature. The four configurations
of table 2.3 differ in the generator, so a difference in the fragments they were
shown would arrive looking exactly like a difference between models. Approximate
search does not give identical pools for free -- 12 of 50 queries on this
collection return a different top-20 than an exhaustive scan -- so the pool is
retrieved once and read from a file afterwards.

The load-bearing tests are `test_replay_never_touches_the_index`, which is the
guarantee that a configuration cannot quietly fetch its own evidence, and
`test_a_drifting_selection_rule_fails_loudly`, which is the guarantee that the
file still describes what the models were actually shown.
"""

import json

import pytest

from src.pipeline.config import WARIANTY
from src.pipeline.contracts import RetrievalContractError, RetrievalTrace, normalize_query
from src.pipeline.dowody import EvidenceFile, EvidenceReplay, query_key, wybierz


def fragment(number, document):
    return {"id_fragmentu": f"chunk-{number}", "id_dokumentu": document,
            "tekst": f"Fragment dowodowy {number}.", "zrodlo": "gus",
            "tytul": "Rocznik", "published_at": "2024-03-01",
            "date_kind": "publikacja", "url": f"https://example.org/f/{number}"}


def candidate(number, document, dense, cross):
    return {"id_fragmentu": f"chunk-{number}", "ocena_kosinusowa": dense,
            "ocena_rerankera": cross, "fragment": fragment(number, document)}


# Dense order and cross-encoder order disagree, which is the whole point of H2;
# documents repeat so the two-per-document cap has something to do.
POOL = [candidate(1, "d1", 0.90, -2.0), candidate(2, "d1", 0.85, 5.0),
        candidate(3, "d1", 0.80, 4.0), candidate(4, "d2", 0.70, 3.0),
        candidate(5, "d3", 0.60, 9.0), candidate(6, "d4", 0.50, 1.0)]

CLAIM = "Twierdzenie   o faktach."


def write_evidence(path, pool=POOL, do_promptu=3, max_z_dokumentu=2, **header_extra):
    query = normalize_query(CLAIM)
    header = {"record_type": "evidence_run", "schema_version": 1, "id_dowodow": "dowody-test",
              "claims_sha256": "b" * 64, "pula_kandydatow": 20, "do_promptu": do_promptu,
              "max_fragmentow_z_dokumentu": max_z_dokumentu, "kolekcja": "korpus",
              "na_serwerze": True, "hnsw_ef": 128}
    header.update(header_extra)
    record = {"record_type": "evidence", "id_twierdzenia": "c-1", "twierdzenie": query,
              "zapytanie_sha256": query_key(query), "kandydaci": pool,
              "wybrane": {w: [c["id_fragmentu"]
                              for c in wybierz(pool, w, do_promptu, max_z_dokumentu)]
                          for w in WARIANTY},
              "czasy_ms": {"kodowanie": 12.0, "wyszukiwanie": 30.0, "reranking": 400.0}}
    path.write_text(json.dumps(header, ensure_ascii=False) + "\n"
                    + json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def evidence(tmp_path):
    return EvidenceFile(write_evidence(tmp_path / "dowody.jsonl"))


def replay(evidence, wariant="gesty_reranking"):
    trace = RetrievalTrace()
    fragments = EvidenceReplay(evidence, wariant)(normalize_query(CLAIM), trace=trace)
    return fragments, trace


def test_both_selections_come_out_of_one_recorded_pool(evidence):
    """H2 compares dense against reranked, so both must be derivable from one pool."""
    _, dense = replay(evidence, "gesty")
    _, reranked = replay(evidence, "gesty_reranking")
    assert [c["id_fragmentu"] for c in dense.selected] == ["chunk-1", "chunk-2", "chunk-4"]
    assert [c["id_fragmentu"] for c in reranked.selected] == ["chunk-5", "chunk-2", "chunk-3"]
    assert [c["id_fragmentu"] for c in dense.candidates] == [c["id_fragmentu"] for c in reranked.candidates]


def test_the_two_per_document_cap_applies_to_both_variants(evidence):
    """Identically, or the cap itself would show up as a reranking effect."""
    for wariant in WARIANTY:
        _, trace = replay(evidence, wariant)
        documents = [c["fragment"]["id_dokumentu"]
                     for c in POOL if c["id_fragmentu"] in
                     {s["id_fragmentu"] for s in trace.selected}]
        assert documents.count("d1") <= 2


def test_the_selected_score_is_the_one_the_choice_was_made_on(evidence):
    """In the dense variant no reranker decided anything; its score stands in."""
    _, dense = replay(evidence, "gesty")
    _, reranked = replay(evidence, "gesty_reranking")
    assert dense.selected[0]["ocena_rerankera"] == 0.90
    assert reranked.selected[0]["ocena_rerankera"] == 9.0


def test_replay_returns_exactly_the_prompt_fields(evidence):
    fragments, _ = replay(evidence)
    assert [f["id_fragmentu"] for f in fragments] == ["chunk-5", "chunk-2", "chunk-3"]
    assert all(set(f) == {"id_fragmentu", "tekst", "zrodlo", "tytul", "published_at",
                          "date_kind", "url"} for f in fragments)


def test_replay_never_touches_the_index(evidence, monkeypatch):
    """A configuration must not be able to fall back on a live query.

    Enforced by construction: the reader imports no retrieval module, so there
    is nothing to fall back to. This fails the test run if that ever changes.
    """
    import sys
    monkeypatch.setitem(sys.modules, "src.retrieval.wyszukiwanie", None)
    fragments, _ = replay(evidence)
    assert len(fragments) == 3


def test_a_missing_claim_is_an_error_rather_than_an_empty_pool(evidence):
    trace = RetrievalTrace()
    with pytest.raises(RetrievalContractError, match="No evidence recorded"):
        EvidenceReplay(evidence)("Twierdzenie spoza pliku.", trace=trace)


def test_whitespace_and_unicode_form_do_not_change_the_lookup(evidence):
    """The orchestration and the file agree because both call one normalization."""
    trace = RetrievalTrace()
    assert EvidenceReplay(evidence)(normalize_query("Twierdzenie \n o  faktach."), trace=trace)


def test_a_drifting_selection_rule_fails_loudly(tmp_path):
    """The stored five and the recomputed five must agree, or the file lies."""
    path = write_evidence(tmp_path / "dowody.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[1]["wybrane"]["gesty_reranking"] = ["chunk-1", "chunk-2", "chunk-3"]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(RetrievalContractError, match="Recomputed selection differs"):
        replay(EvidenceFile(path))


def test_a_file_without_a_run_header_is_refused(tmp_path):
    path = tmp_path / "dowody.jsonl"
    path.write_text('{"record_type": "evidence", "zapytanie_sha256": "x"}\n', encoding="utf-8")
    with pytest.raises(RetrievalContractError, match="no run header"):
        EvidenceFile(path)


def test_an_unsupported_schema_version_is_refused(tmp_path):
    with pytest.raises(RetrievalContractError, match="schema version"):
        EvidenceFile(write_evidence(tmp_path / "dowody.jsonl", schema_version=2))


def test_replay_timings_are_its_own_cost_not_the_recorded_retrieval(evidence):
    """Replaying costs microseconds; quoting it as pipeline latency would be false.

    The build-time timings stay in the file for section 3.4 and H3 to cite.
    """
    _, trace = replay(evidence)
    assert set(trace.timings_ms) == {"kodowanie", "wyszukiwanie", "reranking"}
    assert all(value < 50 for value in trace.timings_ms.values())
    assert evidence.get(normalize_query(CLAIM))["czasy_ms"]["reranking"] == 400.0


def test_an_unknown_variant_is_refused(evidence):
    with pytest.raises(ValueError, match="Unknown variant"):
        EvidenceReplay(evidence, "gesty_z_domena")
