"""The separate reference group must retain the existing error denominators."""
from types import SimpleNamespace

import pytest
import yaml

from src.evaluation import odniesienia
from src.evaluation.statystyka import StatisticsConfig


def fixture_report(last_status):
    records = {
        'a': {'status': 'ok', 'werdykt': 'obalone'},
        'b': {'status': 'ok', 'werdykt': 'nierozstrzygnięte'},
        'c': {'status': 'structural_error', 'werdykt': None},
        'd': {'status': last_status, 'werdykt': 'potwierdzone' if last_status == 'ok' else None}}
    view = SimpleNamespace(records=records, header={}, diagnostics={},
                           coverage=lambda ids: {'complete': last_status == 'ok'})
    reference = dict.fromkeys(records, 'potwierdzone')
    groups = {cid: f'https://demagog.org.pl/{cid}' for cid in records}
    return odniesienia.build_report({'B-RAG': view}, reference, groups,
                                    StatisticsConfig(100, .95, 123, .05))


def test_transport_not_in_denominator_and_no_intervals_for_incomplete_plan():
    result = fixture_report('transport_error')
    item = result['configurations']['B-RAG']
    # One refutation / three CLOSED outcomes (including abstention and structural error).
    assert item['metrics']['falszywe obalenia']['estimate'] == pytest.approx(1/3)
    assert item['denominator'] == 3 and item['false_refutations'] == 1
    assert item['abstentions'] == item['structural_errors'] == 1
    assert item['metrics']['falszywe obalenia']['intervals'] is None
    assert result['complete'] is False and 'comparisons' not in result


def test_completed_reference_plan_uses_all_four_and_both_intervals():
    result = fixture_report('ok')
    metric = result['configurations']['B-RAG']['metrics']['falszywe obalenia']
    assert result['complete'] and metric['estimate'] == .25
    assert metric['n_claims'] == 4
    assert {'classical', 'grouped'} <= metric['intervals'].keys()
    assert set(result['configurations']['B-RAG']['metrics']) == {'falszywe obalenia'}


def test_nontrue_reference_is_rejected():
    with pytest.raises(ValueError, match='only true'):
        odniesienia.build_report({}, {'a': 'obalone'}, {}, None)


def test_reference_is_locked_while_unfrozen_and_has_no_judge_tasks():
    config = yaml.safe_load(open('config/ewaluacja_odniesienia.yaml'))
    assert config['oczekiwane_twierdzenia'] == 52 and config['zadania'] == {}
    assert config['czesc'] == 'testowa'
    # Frozen in the shipped file, so the lock is checked on an unfrozen copy.
    with pytest.raises(SystemExit, match='Odmowa'):
        odniesienia.run_report({**config, 'konfiguracja_zamrozona': False})
