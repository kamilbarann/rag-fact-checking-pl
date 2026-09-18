"""Complete point-24 records, failure durability and resume without live retrieval."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.generation.adapters import ModelReply, TransportError
from src.pipeline.config import load_config
from src.pipeline.contracts import RetrievalContractError, RetrievalTrace
from src.pipeline.journal import RunJournal
from src.pipeline.run import Pipeline, read_claims


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def config(tmp_path):
    generation = yaml.safe_load(Path('config/generation.yaml').read_text())
    generation['transport']['max_attempts'] = 1
    path = tmp_path / 'generation.yaml'
    path.write_text(yaml.safe_dump(generation))
    config = load_config('config/pipeline.yaml')
    config.update(journal=str(tmp_path / 'run.jsonl'), generation_config=str(path),
                  claims_file=str(tmp_path / 'input.jsonl'))
    config['retrieval']['backend_id'] = 'synthetic-v1'
    return config


def evidence():
    return [{'id_fragmentu': f'chunk-{i}', 'tekst': f'Syntetyczny dowód {i}.',
             'zrodlo': 'knf', 'tytul': 'Raport testowy', 'published_at': '2024-01-02',
             'date_kind': 'aktualizacja', 'url': f'https://example.org/report/{i}'} for i in [9, 4, 2, 17, 0]]


def retriever(clock):
    def retrieve(query, *, trace):
        with trace.measure('kodowanie'):
            clock.advance(0.1)
        with trace.measure('wyszukiwanie'):
            clock.advance(0.2)
            trace.candidates = [{'id_fragmentu': f'chunk-{i}', 'ocena_kosinusowa': 1 - i / 100}
                                for i in range(20)]
        with trace.measure('reranking'):
            clock.advance(0.3)
            trace.selected = [{'id_fragmentu': row['id_fragmentu'], 'ocena_rerankera': 4 - i / 10}
                              for i, row in enumerate(evidence())]
        return evidence()
    return Mock(side_effect=retrieve)


def response(citations=None):
    return json.dumps({'werdykt': 'obalone', 'uzasadnienie': 'Dowód przeczy twierdzeniu [1].',
                       'cytowania': [1] if citations is None else citations}, ensure_ascii=False)


def model(clock, *results):
    adapter = Mock()
    adapter.request_body.side_effect = lambda messages: {'messages': copy.deepcopy(messages)}
    queue = iter(results)
    def send(body):
        clock.advance(0.4)
        result = next(queue)
        if isinstance(result, BaseException):
            raise result
        return ModelReply(result, {'text': result})
    adapter.send.side_effect = send
    return adapter


def journal_rows(config):
    return [json.loads(line) for line in Path(config['journal']).read_text().splitlines()]


def test_complete_record_has_twenty_candidates_five_scores_and_independent_stage_times(config):
    clock = Clock()
    retrieve = retriever(clock)
    adapter = model(clock, response())
    pipeline = Pipeline(config, retrieve=retrieve, adapter=adapter, clock=clock)
    result = pipeline.process('claim-1', '  Syntetyczne\n twierdzenie. ')
    assert result['id_przebiegu'] == config['run_id']
    assert result['id_twierdzenia'] == 'claim-1'
    assert result['nazwa_konfiguracji'] == 'B-RAG'
    assert result['model'] == 'Bielik-11B-v3.0-Instruct'
    assert result['wersja_promptu'] == 'verdict_rag_v1'
    assert [r['id_fragmentu'] for r in result['kandydaci']] == [f'chunk-{i}' for i in range(20)]
    assert [r['ocena_kosinusowa'] for r in result['kandydaci']] == [1-i/100 for i in range(20)]
    assert [r['id_fragmentu'] for r in result['wybrane']['po_rerankingu']] == [r['id_fragmentu'] for r in evidence()]
    assert [r['ocena_rerankera'] for r in result['wybrane']['po_rerankingu']] == [4-i/10 for i in range(5)]
    assert result['odpowiedz_surowa'] == response()
    assert result['werdykt'] == 'obalone' and result['cytowania'] == [1]
    assert result['blad'] is None and result['zamkniety'] and result['uwzglednic_w_metrykach']
    assert not result['do_ponowienia']
    assert result['czasy_ms'] == pytest.approx({'kodowanie': 100, 'wyszukiwanie': 200,
                                               'reranking': 300, 'generowanie': 400, 'razem': 1000})
    assert retrieve.call_args.args == ('Syntetyczne twierdzenie.',)
    assert set(retrieve.call_args.kwargs) == {'trace'}
    assert 'Data aktualizacji strony' in result['prompt']
    assert not any(r['id_fragmentu'] in result['prompt'] for r in evidence())
    rows = journal_rows(config)
    assert len(rows) == 2 and rows[1] == result
    assert rows[0]['config'] == config
    assert rows[0]['generation_config']['run_id'] == config['run_id']
    assert rows[0]['corpus'] == config['corpus'] and rows[0]['source_sha256']
    assert rows[0]['prompts']['rag']['sha256'] == result['prompt_sha256']


def test_record_is_flushed_before_advancing_to_next_claim(config):
    clock = Clock()
    pipeline = Pipeline(config, retrieve=retriever(clock), adapter=model(clock, response()), clock=clock)
    def claims():
        yield 'claim-1', 'Pierwsze.'
        assert journal_rows(config)[1]['status'] == 'ok'
        raise RuntimeError('Input stream failed midway')
    with pytest.raises(RuntimeError, match='midway'):
        list(pipeline.run(claims()))
    assert len(journal_rows(config)) == 2


def test_transport_resume_updates_one_row_and_preserves_previous_attempt_and_scores(config):
    clock = Clock()
    adapter = model(clock, TransportError('timeout', retryable=True), response())
    retrieve = retriever(clock)
    pipeline = Pipeline(config, retrieve=retrieve, adapter=adapter, clock=clock)
    failed = pipeline.process('claim-1', 'Twierdzenie.')
    assert failed['status'] == 'transport_error' and failed['do_ponowienia']
    assert not failed['uwzglednic_w_metrykach'] and not failed['zamkniety']
    assert failed['blad']['rodzaj'] == 'transport_error'
    assert len(failed['kandydaci']) == 20
    clock.advance(50000)  # A long pause between invocations is not processing time.
    result = pipeline.process('claim-1', 'Twierdzenie.')
    assert result['status'] == 'ok' and result['numer_proby'] == 2
    assert result['historia_prob'][0]['status'] == 'transport_error'
    assert result['historia_prob'][0]['kandydaci'] == failed['kandydaci']
    assert result['czasy_ms']['razem'] == pytest.approx(1000)
    assert result['historia_prob'][0]['czasy_ms']['razem'] == pytest.approx(1000)
    assert len(journal_rows(config)) == 2
    assert retrieve.call_count == 2
    assert [a['status'] for a in result['generation_checkpoint']['attempts']] == ['transport_error', 'ok']


def test_structural_error_is_closed_and_counts_for_metrics(config):
    clock = Clock()
    adapter, retrieve = model(clock, 'bad json', '{}'), retriever(clock)
    pipeline = Pipeline(config, retrieve=retrieve, adapter=adapter, clock=clock)
    result = pipeline.process('claim-1', 'Twierdzenie.')
    assert result['status'] == 'structural_error' and result['werdykt'] is None
    assert result['blad']['rodzaj'] == 'structural_error' and result['blad']['powod']
    assert result['zamkniety'] and result['uwzglednic_w_metrykach'] and not result['do_ponowienia']
    assert result['czasy_ms']['generowanie'] == pytest.approx(800)
    assert pipeline.process('claim-1', 'Twierdzenie.') == result
    assert retrieve.call_count == 1 and adapter.send.call_count == 2
    assert len(journal_rows(config)) == 2


def test_interrupt_during_repair_keeps_bad_answer_and_does_not_grant_extra_repair(config):
    clock = Clock()
    adapter = model(clock, 'bad first answer', KeyboardInterrupt(), 'bad second answer')
    pipeline = Pipeline(config, retrieve=retriever(clock), adapter=adapter, clock=clock)
    with pytest.raises(KeyboardInterrupt):
        pipeline.process('claim-1', 'Twierdzenie.')
    saved = journal_rows(config)[1]
    assert saved['status'] == 'interrupted' and saved['do_ponowienia']
    assert saved['odpowiedz_surowa'] == 'bad first answer'
    assert saved['generation_checkpoint']['resume_state']['repair_round'] == 1
    result = pipeline.process('claim-1', 'Twierdzenie.')
    assert result['status'] == 'structural_error'
    assert len(journal_rows(config)) == 2
    assert adapter.send.call_args_list[-1].args == adapter.send.call_args_list[-2].args
    assert [r['response_text'] for r in result['generation_checkpoint']['attempts']] == [
        'bad first answer', 'bad second answer']


def test_all_retrieval_diagnostics_are_on_disk_before_the_model_is_called(config):
    clock = Clock()
    adapter = model(clock, response())
    original = adapter.send.side_effect
    def inspect(body):
        saved = journal_rows(config)[1]
        assert saved['status'] == 'in_progress'
        assert len(saved['kandydaci']) == 20 and len(saved['wybrane']['po_rerankingu']) == 5
        assert saved['prompt'] and saved['odwzorowanie_numerow']
        return original(body)
    adapter.send.side_effect = inspect
    Pipeline(config, retrieve=retriever(clock), adapter=adapter, clock=clock).process('claim-1', 'Twierdzenie.')


def test_unconnected_retrieval_is_not_a_fake_abstention(config):
    adapter = Mock()
    result = Pipeline(config, adapter=adapter).process('claim-1', 'Twierdzenie.')
    assert result['status'] == 'transport_error'
    assert result['werdykt'] is None and not result['uwzglednic_w_metrykach']
    assert result['kandydaci'] is None and result['wybrane']['po_rerankingu'] is None
    assert result['czasy_ms']['generowanie'] is None
    adapter.send.assert_not_called()


def test_no_retrieval_has_empty_lists_zero_skipped_timings_and_no_retrieval_call(config):
    # A no-retrieval configuration carries no evidence file at all: it is given
    # no fragments, so a path or a variant there would name evidence that never
    # reached a prompt.
    config['retrieval'].update(enabled=False, dowody=None, dowody_sha256=None, wariant=None)
    config['configuration_name'] = 'B-LLM'
    clock, retrieve = Clock(), Mock(side_effect=AssertionError('Retrieval forbidden'))
    result = Pipeline(config, retrieve=retrieve, adapter=model(clock, response([])), clock=clock).process('c', 'T.')
    assert result['kandydaci'] == [] and result['wybrane']['po_rerankingu'] == []
    assert result['czasy_ms'] == pytest.approx({'kodowanie': 0, 'wyszukiwanie': 0,
                                               'reranking': 0, 'generowanie': 400, 'razem': 400})
    assert result['wersja_promptu'] == 'verdict_no_retrieval_v1' and result['cytowania'] == []
    retrieve.assert_not_called()


def test_backend_failure_preserves_available_scores_and_distinguishes_unknown_from_zero_times(config):
    clock = Clock()
    def failed_retrieve(query, *, trace):
        with trace.measure('kodowanie'):
            clock.advance(.1)
        with trace.measure('wyszukiwanie'):
            clock.advance(.2)
            trace.candidates = [{'id_fragmentu': 'found-before-disconnect', 'ocena_kosinusowa': .8}]
            raise TransportError('retrieval disconnected', retryable=True)
    result = Pipeline(config, retrieve=failed_retrieve, adapter=Mock(), clock=clock).process('c', 'T.')
    assert result['kandydaci'][0]['id_fragmentu'] == 'found-before-disconnect'
    assert result['czasy_ms']['kodowanie'] == pytest.approx(100)
    assert result['czasy_ms']['wyszukiwanie'] == pytest.approx(200)
    assert result['czasy_ms']['reranking'] is None and result['czasy_ms']['generowanie'] is None
    assert result['blad']['etap'] == 'wyszukiwanie'


@pytest.mark.parametrize('fault', ['missing_time', 'missing_candidates', 'nan_score', 'wrong_selection', 'too_many'])
def test_incomplete_backend_contract_is_recorded_and_never_repaired_by_orchestration(config, fault):
    clock = Clock()
    valid = retriever(clock)
    def broken(query, *, trace):
        result = valid(query, trace=trace)
        if fault == 'missing_time':
            trace.timings_ms['reranking'] = None
        elif fault == 'missing_candidates':
            trace.candidates = None
        elif fault == 'nan_score':
            trace.candidates[0]['ocena_kosinusowa'] = float('nan')
        elif fault == 'wrong_selection':
            trace.selected.reverse()
        else:
            result.append(result[0])
        return result
    adapter = Mock()
    with pytest.raises((RetrievalContractError, ValueError)):
        Pipeline(config, retrieve=broken, adapter=adapter, clock=clock).process('c', 'T.')
    saved = journal_rows(config)[1]
    assert saved['status'] == 'pipeline_error' and saved['blad']['powod']
    assert not saved['uwzglednic_w_metrykach'] and not saved['zamkniety']
    if fault == 'nan_score':
        assert 'nan' in saved['niepoprawna_diagnostyka_wyszukiwania']
    adapter.send.assert_not_called()


def test_changed_claim_or_configuration_cannot_overwrite_completed_result(config):
    clock = Clock()
    pipeline = Pipeline(config, retrieve=retriever(clock), adapter=model(clock, response()), clock=clock)
    original = pipeline.process('c', 'T.')
    with pytest.raises(ValueError, match='text changed'):
        pipeline.process('c', 'Other text')
    config['configuration_name'] = 'changed'
    with pytest.raises(ValueError, match='configuration'):
        Pipeline(config).process('c', 'T.')
    assert journal_rows(config)[1] == original


def test_same_claim_in_a_different_run_is_processed_independently(config):
    clock = Clock()
    adapter = model(clock, response(), response())
    Pipeline(config, retrieve=retriever(clock), adapter=adapter, clock=clock).process('same-id', 'T.')
    config.update(run_id='different-run', journal=config['journal'] + '.other')
    result = Pipeline(config, retrieve=retriever(clock), adapter=adapter, clock=clock).process('same-id', 'T.')
    assert adapter.send.call_count == 2 and result['id_przebiegu'] == 'different-run'


def test_partial_last_line_is_repaired_and_middle_corruption_is_not_ignored(config):
    clock = Clock()
    pipeline = Pipeline(config, retrieve=retriever(clock), adapter=model(clock, response(), response()), clock=clock)
    pipeline.process('one', 'T.')
    path = Path(config['journal'])
    with path.open('ab') as f:
        f.write(b'{"id_twierdzenia": "partial')
    pipeline.process('two', 'T.')
    assert len(journal_rows(config)) == 3
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b'broken\n' + b''.join(lines[1:]))
    with pytest.raises(ValueError, match='Corrupt'):
        pipeline.process('one', 'T.')


def test_atomic_replacement_failure_preserves_previous_record(config, monkeypatch):
    header = {'record_type': 'run', 'id_przebiegu': 'r'}
    journal = RunJournal(config['journal'], header)
    row = {'id_przebiegu': 'r', 'id_twierdzenia': 'c', 'status': 'transport_error'}
    with journal.transaction():
        journal.save(row)
    original = Path(config['journal']).read_bytes()
    import src.pipeline.journal as module
    with journal.transaction():
        monkeypatch.setattr(module.os, 'replace', Mock(side_effect=OSError('simulated disk failure')))
        with pytest.raises(OSError):
            journal.save({**row, 'status': 'ok'})
    assert Path(config['journal']).read_bytes() == original


def test_read_claims_does_not_pass_researcher_labels(config):
    Path(config['claims_file']).write_text(json.dumps({
        'id_twierdzenia': 'c', 'tekst_twierdzenia': 'T.',
        'domena': 'hidden', 'werdykt': 'hidden', 'uzasadnienie': 'hidden'}))
    assert list(read_claims(config['claims_file'])) == [('c', 'T.')]


def test_timing_trace_cannot_overlap_stages_or_replay_historical_durations(config):
    clock = Clock()
    trace = RetrievalTrace(clock=clock)
    with trace.measure('kodowanie'):
        with pytest.raises(RetrievalContractError):
            with trace.measure('wyszukiwanie'):
                pass
    valid = retriever(clock)
    def inaccurate(query, *, trace):
        fragments = valid(query, trace=trace)
        trace.timings_ms['kodowanie'] = 9999
        return fragments
    with pytest.raises(RetrievalContractError, match='duration'):
        Pipeline(config, retrieve=inaccurate, adapter=Mock(), clock=clock).process('c', 'T.')
    assert journal_rows(config)[1]['status'] == 'pipeline_error'


def test_success_checkpoint_prevents_duplicate_model_call_after_final_write_interruption(config, monkeypatch):
    clock = Clock()
    adapter = model(clock, response())
    pipeline = Pipeline(config, retrieve=retriever(clock), adapter=adapter, clock=clock)
    original = pipeline.generator.generate_record
    def interrupt_after_response(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt()
    monkeypatch.setattr(pipeline.generator, 'generate_record', interrupt_after_response)
    with pytest.raises(KeyboardInterrupt):
        pipeline.process('c', 'T.')
    assert journal_rows(config)[1]['generation_checkpoint']['status'] == 'ok'
    assert journal_rows(config)[1]['zamkniety']
    monkeypatch.setattr(pipeline.generator, 'generate_record', original)
    result = pipeline.process('c', 'T.')
    assert result['status'] == 'ok' and result['numer_proby'] == 1
    adapter.send.assert_called_once()
