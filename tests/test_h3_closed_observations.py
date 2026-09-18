"""Hand-calculated latency denominators; no GPU and no recorded outcomes."""
from copy import deepcopy

import pytest

from src.experiments import h3
from src.experiments.h3_cuda_probe import probe_report
from tests.test_h3 import Clock, Engine, generation_evidence


def attempt(status, total):
    return {'status': status, 'generation': generation_evidence(),
            'czasy_ms': {'kodowanie': 1000, 'wyszukiwanie': 1000,
                        'reranking': 1000, 'generowanie': total - 3000, 'razem': total}}


def test_closed_primary_and_ok_decomposition_with_hand_calculation():
    # Closed [6000,10000,14000,22000]: median=(10000+14000)/2=12000;
    # inclusive P90=14000+0.7*(22000-14000)=19600.
    # OK [6000,10000]: median=8000; P90=6000+0.9*4000=9600.
    # Structural errors=2/4=0.5. Warmup 999999 belongs to neither denominator.
    rows = [{'id_twierdzenia': 'a', 'warmups': [attempt('ok', 999999)],
             'repetitions': [[attempt('ok', 6000)], [attempt('ok', 10000)],
                             [attempt('structural_error', 14000)],
                             [attempt('structural_error', 22000)]]}]
    result = h3.latency_summary(rows, 4)
    assert result['complete']
    assert result['all_closed']['stages_ms']['razem'] == {'median': 12000, 'p90': 19600}
    assert result['ok_only']['stages_ms']['razem'] == {'median': 8000, 'p90': 9600}
    assert result['structural_error_rate'] == .5
    probe = probe_report(deepcopy(rows), {'claim_count': 1, 'repetitions': 4})
    assert probe['all_closed'] == result['all_closed']
    assert probe['ok_only'] == result['ok_only']
    assert probe['warmups_excluded'] == 1


@pytest.mark.parametrize('status', ['transport_error', 'interrupted', 'pipeline_error', 'in_progress'])
def test_nonclosed_attempt_is_not_an_observation_and_plan_is_incomplete(status):
    rows = [{'id_twierdzenia': 'a', 'warmups': [],
             'repetitions': [[attempt('ok', 6000)], [attempt(status, 999999)]]}]
    result = h3.latency_summary(rows, 2)
    assert not result['complete']
    assert result['all_closed']['observations'] == 1
    assert result['all_closed']['stages_ms']['razem'] == {'median': 6000, 'p90': 6000}


def test_zero_observations_and_zero_ok_are_explicitly_undefined():
    empty = h3.latency_summary([], 6)
    assert not empty['complete'] and empty['structural_error_rate'] is None
    assert empty['all_closed']['stages_ms']['razem'] == {'median': None, 'p90': None}
    assert empty['ok_only']['observations'] == 0
    structural = h3.latency_summary([{'warmups': [], 'repetitions': [[attempt('structural_error', 8000)]]}], 1)
    assert structural['complete'] and structural['structural_error_rate'] == 1
    assert structural['ok_only']['stages_ms']['razem'] == {'median': None, 'p90': None}


def test_structural_error_must_pass_the_same_cache_checks():
    item = attempt('structural_error', 12000)
    item['generation']['attempts'][0]['raw_response']['h3_prompt']['cached_prompt_tokens'] = 1
    result = h3.latency_summary([{'warmups': [], 'repetitions': [[item]]}], 1)
    assert not result['complete'] and result['cache_failure']
    assert result['all_closed']['observations'] == 0


def test_measurement_includes_repair_time_before_durable_structural_error():
    clock = Clock()
    class RepairEngine(Engine):
        def generate(self, *args):
            result = super().generate(*args)
            self.clock.now += .012  # Repair call, inside the same service completion.
            repair = deepcopy(result['attempts'][0])
            repair['repair_round'] = 1
            result['attempts'].append(repair)
            result['status'] = 'structural_error'
            return result
    row = h3.measure(RepairEngine(clock), {'id': 'a', 'text': 'synthetic'}, clock)
    assert row['status'] == 'structural_error'
    assert row['czasy_ms']['generowanie'] == pytest.approx(16)
    assert row['czasy_ms']['razem'] == pytest.approx(22)
    report = h3.latency_summary([{'warmups': [], 'repetitions': [[row]]}], 1)
    assert report['all_closed']['stages_ms']['razem']['median'] == pytest.approx(22)
