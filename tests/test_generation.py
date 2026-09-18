"""Verdict protocol tests use synthetic claims and provider responses only."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from src.generation.adapters import HTTPAdapter, ModelReply, TransportError, create_adapter
from src.generation.config import load_config, validate_config
from src.generation.prompts import EvidenceFragment, PromptInputError, PromptTemplate, build_prompt
from src.generation.responses import StructuralError, parse_response
from src.generation.verdict import VerdictGenerator


@pytest.fixture
def config(tmp_path):
    value = load_config('config/generation.yaml')
    value['journal'] = str(tmp_path / 'generation.jsonl')
    return value


@pytest.fixture
def fragment():
    return EvidenceFragment('persistent-gus-123', 'W syntetycznej tabeli podano 7 przypadków.',
                            'gus', 'Raport próbny', '2024-01-02', 'publikacja',
                            'https://example.org/report')


def answer(verdict='potwierdzone', citations=None, explanation='W tabeli podano 7 przypadków [1].'):
    return json.dumps({'werdykt': verdict, 'uzasadnienie': explanation,
                       'cytowania': [1] if citations is None else citations}, ensure_ascii=False)


def fake_adapter(*responses):
    adapter = Mock()
    adapter.request_body.side_effect = lambda messages: {'messages': copy.deepcopy(messages)}
    adapter.send.side_effect = [ModelReply(r, {'raw': r}) if isinstance(r, str) else r for r in responses]
    return adapter


def test_prompt_preserves_all_five_fragments_order_text_and_dates(config, fragment):
    evidence = [replace(fragment, chunk_id=f'persistent-{i}', text=f'Oryginalny fragment {i}.\nDrugi wiersz.',
                        date_kind='aktualizacja' if i % 2 else 'publikacja') for i in range(5)]
    before = copy.deepcopy(evidence)
    prompt = build_prompt('Przykładowe twierdzenie.', evidence, retrieval=True,
                          template=PromptTemplate.read(config['prompts']['rag']))
    assert evidence == before
    assert prompt.citation_map == {str(i + 1): f'persistent-{i}' for i in range(5)}
    assert not any(f.chunk_id in prompt.text for f in evidence)
    positions = [prompt.text.index(f.text) for f in evidence]
    assert positions == sorted(positions)
    assert 'Data publikacji wersji: 2024-01-02' in prompt.text
    assert 'Data aktualizacji strony: 2024-01-02' in prompt.text


def test_retrieval_wire_fields_are_explicit_and_extra_scores_do_not_select(config, fragment):
    row = {'id_fragmentu': fragment.chunk_id, 'tekst': fragment.text, 'zrodlo': fragment.source,
           'tytul': fragment.title, 'published_at': fragment.published_at, 'date_kind': fragment.date_kind,
           'url': fragment.url, 'score': -100, 'domeny': ['nadzor_finansowy']}
    built = build_prompt('Twierdzenie.', [row], retrieval=True,
                         template=PromptTemplate.read(config['prompts']['rag']))
    assert fragment.text in built.text
    assert 'nadzor_finansowy' not in built.text
    del row['date_kind']
    with pytest.raises(PromptInputError, match='date_kind'):
        build_prompt('Twierdzenie.', [row], retrieval=True, template=built.template)


@pytest.mark.parametrize('changes', [{'published_at': ''}, {'published_at': '2024-02-30'},
                                    {'published_at': '20240102'}, {'date_kind': 'inne'}, {'text': ''}])
def test_invalid_fragment_rejects_entire_call(config, fragment, changes):
    with pytest.raises(PromptInputError):
        build_prompt('Twierdzenie.', [fragment, replace(fragment, **changes)], retrieval=True,
                     template=PromptTemplate.read(config['prompts']['rag']))


def test_six_fragments_are_not_silently_truncated(config, fragment):
    with pytest.raises(PromptInputError, match='at most five'):
        build_prompt('Twierdzenie.', [fragment] * 6, retrieval=True,
                     template=PromptTemplate.read(config['prompts']['rag']))


def test_no_retrieval_rejects_evidence_and_empty_rag_is_explicit(config, fragment):
    with pytest.raises(PromptInputError, match='discard'):
        build_prompt('Twierdzenie.', [fragment], retrieval=False,
                     template=PromptTemplate.read(config['prompts']['no_retrieval']))
    built = build_prompt('Twierdzenie.', [], retrieval=True,
                         template=PromptTemplate.read(config['prompts']['rag']))
    assert 'Nie przekazano fragmentów' in built.text
    assert built.citation_map == {}


def test_template_replacement_does_not_interpret_claim_placeholders(config):
    claim = 'Twierdzenie z $fragments, {nawiasami} i "cytatem".'
    built = build_prompt(claim, [], retrieval=False,
                         template=PromptTemplate.read(config['prompts']['no_retrieval']))
    assert json.dumps(claim, ensure_ascii=False) in built.text


@pytest.mark.parametrize('wrapper', ['{}', 'Wynik:\n```json\n{}\n```\nKoniec.', '```\n{}\n```'])
def test_first_json_object_handles_fences_and_braces_in_strings(wrapper):
    raw = answer(explanation='Znak } i cytat "{tekst}" w opisie [1].')
    assert parse_response(wrapper.format(raw), fragment_count=1, retrieval=True).werdykt == 'potwierdzone'


@pytest.mark.parametrize('raw', [
    'brak obiektu', '{"werdykt":', '{bad json}',
    '{"werdykt":"obalone","werdykt":"potwierdzone","uzasadnienie":"x","cytowania":[]}',
    answer(citations=[True]), answer(citations=[1.0]), answer(citations=['1']),
    answer(citations=[0]), answer(citations=[2]), answer(explanation='   '),
    answer(verdict='prawda'), '{"werdykt":[],"uzasadnienie":"x","cytowania":[]}',
    '{"werdykt":"obalone","uzasadnienie":"x","cytowania":[NaN]}',
    '{"werdykt":"obalone","uzasadnienie":"x","cytowania":[],"extra":1}',
])
def test_structural_errors_are_not_coerced(raw):
    with pytest.raises(StructuralError):
        parse_response(raw, fragment_count=1, retrieval=True)


def test_later_valid_object_does_not_hide_first_invalid_answer():
    with pytest.raises(StructuralError):
        parse_response('{}\n' + answer(), fragment_count=1, retrieval=True)
    with pytest.raises(StructuralError):
        parse_response(answer(), fragment_count=0, retrieval=True)
    # An empty citation list with a decisive verdict is legitimate only where the
    # prompt supplies no numbered fragments, which is the no-retrieval variant.
    assert parse_response(answer(citations=[]), fragment_count=0, retrieval=False).cytowania == []


@pytest.mark.parametrize('provider', ['bielik', 'openai', 'anthropic', 'gemini'])
def test_provider_wire_payload_has_no_system_json_mode_or_tools(config, provider):
    config['model_profile'] = provider
    session = Mock()
    adapter = create_adapter(config, session=session,
                             environ={m['api_key_env']: 'synthetic-secret' for m in config['models'].values()
                                      if m['api_key_env']})
    messages = [{'role': 'user', 'content': 'Prompt identyczny.'},
                {'role': 'assistant', 'content': 'Wadliwa odpowiedź.'},
                {'role': 'user', 'content': 'Stałe przypomnienie.'}]
    body = adapter.request_body(messages)
    wire = json.dumps(body)
    for forbidden in ('system', 'response_format', 'responseMimeType', 'responseSchema',
                      'output_config', 'tools', 'tool_choice', 'synthetic-secret'):
        assert forbidden not in wire
    if provider == 'gemini':
        assert [x['role'] for x in body['contents']] == ['user', 'model', 'user']
        assert [x['parts'][0]['text'] for x in body['contents']] == [m['content'] for m in messages]
        assert body['generationConfig'] == {'temperature': 0, 'maxOutputTokens': 512, 'seed': 42}
    else:
        assert body['messages'] == messages
        assert body['temperature'] == 0
        assert body['max_completion_tokens' if provider == 'openai' else 'max_tokens'] == 512
        assert ('seed' in body) == (provider != 'anthropic')
    with pytest.raises(ValueError):
        adapter.request_body([{'role': 'system', 'content': 'Not allowed'}])


@pytest.mark.parametrize('provider,body,expected', [
    ('openai', {'choices': [{'message': {'content': 'odpowiedź'}}]}, 'odpowiedź'),
    ('bielik', {'choices': [{'message': {'content': 'odpowiedź'}}]}, 'odpowiedź'),
    ('openai', {'choices': [{'message': {'content': None, 'refusal': 'odmowa'}}]}, 'odmowa'),
    ('anthropic', {'content': [{'type': 'thinking', 'thinking': 'hidden'},
                               {'type': 'text', 'text': 'odpowiedź'}]}, 'odpowiedź'),
    ('gemini', {'candidates': [{'content': {'parts': [{'text': 'hidden', 'thought': True},
                                                     {'text': 'odpowiedź'}]}}]}, 'odpowiedź'),
    ('gemini', {'promptFeedback': {'blockReason': 'SAFETY'}}, ''),
])
def test_provider_response_extraction(config, provider, body, expected):
    config['model_profile'] = provider
    session = Mock()
    session.post.return_value = Mock(status_code=200, headers={'x-request-id': 'req-1'})
    session.post.return_value.json.return_value = body
    adapter = create_adapter(config, session=session, environ={
        'OPENAI_API_KEY': 'fake', 'ANTHROPIC_API_KEY': 'fake', 'GEMINI_API_KEY': 'fake'})
    reply = adapter.send(adapter.request_body([{'role': 'user', 'content': 'Pytanie'}]))
    assert reply.text == expected and reply.raw_response == body and reply.request_id == 'req-1'
    assert session.post.call_args.kwargs['allow_redirects'] is False


@pytest.mark.parametrize('status,retryable', [(429, True), (503, True), (408, True),
                                            (401, False), (403, False), (400, False), (302, False)])
def test_http_errors_are_transport_not_structural(config, status, retryable):
    session = Mock()
    session.post.return_value = Mock(status_code=status, headers={'Retry-After': '7'})
    adapter = create_adapter(config, session=session)
    with pytest.raises(TransportError) as caught:
        adapter.send(adapter.request_body([{'role': 'user', 'content': 'Pytanie'}]))
    assert caught.value.retryable == retryable and caught.value.status_code == status
    assert caught.value.retry_after == 7


def test_invalid_api_envelope_and_timeout_are_transport_errors(config):
    session = Mock()
    session.post.return_value = Mock(status_code=200, headers={})
    session.post.return_value.json.return_value = {'unexpected': 'shape'}
    adapter = create_adapter(config, session=session)
    with pytest.raises(TransportError, match='envelope'):
        adapter.send({})
    session.post.side_effect = requests.Timeout('This might contain a secret')
    with pytest.raises(TransportError) as caught:
        adapter.send({})
    assert str(caught.value) == 'Timeout' and caught.value.retryable


def test_structural_repair_has_same_prompt_bad_answer_and_fixed_reminder(config, fragment):
    adapter = fake_adapter('Nie JSON.', answer())
    result = VerdictGenerator(config, adapter=adapter).generate('test-1', 'Syntetyczne twierdzenie.', [fragment])
    calls = [c.args[0]['messages'] for c in adapter.send.call_args_list]
    assert calls[0] == [{'role': 'user', 'content': result['prompt']}]
    assert calls[1] == calls[0] + [{'role': 'assistant', 'content': 'Nie JSON.'},
                                 {'role': 'user', 'content': Path(config['prompts']['repair']).read_text().strip()}]
    assert result['status'] == 'ok'
    assert [a['status'] for a in result['attempts']] == ['structural_error', 'ok']
    rows = [json.loads(line) for line in Path(config['journal']).read_text().splitlines()]
    assert rows[0]['config'] == config
    assert rows[1]['attempts'][0]['response_text'] == 'Nie JSON.'
    assert rows[1]['odwzorowanie_numerow'] == {'1': fragment.chunk_id}


def test_two_bad_answers_are_structural_error_not_abstention_and_not_repeated(config, fragment):
    adapter = fake_adapter('Zła odpowiedź.', '{}')
    generator = VerdictGenerator(config, adapter=adapter)
    result = generator.generate('test-1', 'Twierdzenie.', [fragment])
    assert result['status'] == 'structural_error' and result['werdykt'] is None
    assert len(result['attempts']) == 2
    assert generator.generate('test-1', 'Twierdzenie.', [fragment]) == result
    assert adapter.send.call_count == 2


def test_transport_retry_has_identical_request_and_exponential_backoff(config, fragment):
    adapter = fake_adapter(TransportError('timeout', retryable=True),
                           TransportError('limit', retryable=True, retry_after=9), answer())
    sleep = Mock()
    result = VerdictGenerator(config, adapter=adapter, sleep=sleep).generate('test-1', 'Twierdzenie.', [fragment])
    assert result['status'] == 'ok'
    assert [c.args[0] for c in sleep.call_args_list] == [2, 9]
    calls = [c.args[0] for c in adapter.send.call_args_list]
    assert calls[0] == calls[1] == calls[2]
    assert [a['repair_round'] for a in result['attempts']] == [0, 0, 0]


def test_exhausted_transport_during_repair_resumes_that_repair(config, fragment):
    config['transport']['max_attempts'] = 2
    adapter = fake_adapter('Wadliwy format.', TransportError('timeout', retryable=True),
                           TransportError('timeout', retryable=True), answer())
    generator = VerdictGenerator(config, adapter=adapter, sleep=Mock())
    interrupted = generator.generate('test-1', 'Twierdzenie.', [fragment])
    assert interrupted['status'] == 'transport_error' and interrupted['werdykt'] is None
    resumed = generator.generate('test-1', 'Twierdzenie.', [fragment])
    assert resumed['status'] == 'ok' and len(resumed['attempts']) == 4
    assert adapter.send.call_args_list[-1].args == adapter.send.call_args_list[-2].args
    assert resumed['attempts'][-1]['repair_round'] == 1


def test_permanent_api_error_is_not_retried(config, fragment):
    adapter = fake_adapter(TransportError('HTTP 401', retryable=False, status_code=401))
    sleep = Mock()
    result = VerdictGenerator(config, adapter=adapter, sleep=sleep).generate('test-1', 'Twierdzenie.', [fragment])
    assert result['status'] == 'transport_error'
    adapter.send.assert_called_once()
    sleep.assert_not_called()


def test_no_retrieval_journals_empty_map_and_no_citations(config):
    config['retrieval'] = False
    result = VerdictGenerator(config, adapter=fake_adapter(answer(citations=[]))).generate('test-1', 'Twierdzenie.')
    assert result['status'] == 'ok' and result['cytowania'] == []
    assert result['odwzorowanie_numerow'] == {}


def test_journal_handles_partial_tail_but_rejects_changed_evidence(config, fragment):
    generator = VerdictGenerator(config, adapter=fake_adapter(answer(), answer()))
    generator.generate('test-1', 'Twierdzenie.', [fragment])
    with Path(config['journal']).open('ab') as handle:
        handle.write(b'{"partial":')
    result = generator.generate('test-2', 'Drugie twierdzenie.', [fragment])
    assert result['status'] == 'ok'
    assert len([json.loads(line) for line in Path(config['journal']).read_text().splitlines()]) == 3
    with pytest.raises(ValueError, match='changed'):
        generator.generate('test-1', 'Zmienione twierdzenie.', [fragment])


def test_journal_refuses_changed_config_and_does_not_need_api_key_for_completed_claim(config, fragment):
    VerdictGenerator(config, adapter=fake_adapter(answer())).generate('test-1', 'Twierdzenie.', [fragment])
    assert VerdictGenerator(config).generate('test-1', 'Twierdzenie.', [fragment])['status'] == 'ok'
    config['generation']['seed'] += 1
    with pytest.raises(ValueError, match='configuration'):
        VerdictGenerator(config).generate('test-1', 'Twierdzenie.', [fragment])


@pytest.mark.parametrize('section,key,value', [('generation', 'temperature', 0.5),
    ('generation', 'max_tokens', 1024), ('generation', 'structural_retries', 2),
    ('generation', 'response_format', 'json'), ('transport', 'max_attempts', 0)])
def test_comparison_parameters_cannot_silently_drift(config, section, key, value):
    config[section][key] = value
    with pytest.raises(ValueError):
        validate_config(config)
