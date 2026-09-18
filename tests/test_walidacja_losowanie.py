"""Sampling on invented IDs only; never draw the real final review sample."""
from copy import deepcopy
from pathlib import Path
import random

import pytest
import yaml

from src.evaluation import walidacja_losowanie as sample


@pytest.fixture
def plan():
    return yaml.safe_load(Path('config/walidacja_sedziego.yaml').read_text())


def test_pending_protocol_stops_before_loading_any_final_data(plan, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('Final inputs must not be read before the protocol gate')
    monkeypatch.setattr(sample, 'verify_freeze', forbidden)
    pending = deepcopy(plan)
    pending['acceptance']['status'] = 'pending_author_decision'
    plan_path = tmp_path / 'pending.yaml'
    plan_path.write_text(yaml.safe_dump(pending, allow_unicode=True), encoding='utf-8')
    with pytest.raises(ValueError, match='pending'):
        sample.export_final(plan_path, 'hit', tmp_path / 'form.csv')
    assert not (tmp_path / 'form.csv').exists()


def test_hit_draws_30_whole_claims_and_all_20_pairs_stably(plan):
    rows = [{'id_twierdzenia': f'synthetic-{i:03}', 'id_fragmentu': f'f-{j:02}',
             'id_jednostki': f'{i:03}-{j:02}'} for i in range(77) for j in range(20)]
    selected, key, manifest = sample.select_forms(rows, [], 'hit', plan)
    assert len(selected) == 600 and not key
    expected = random.Random(20260910).sample(sorted({r['id_twierdzenia'] for r in rows}), 30)
    assert manifest['sampling_frames']['H2']['selected_claims_draw_order'] == expected
    assert all(sum(r['id_twierdzenia'] == cid for r in selected) == 20 for cid in expected)
    assert sample.select_forms(list(reversed(rows)), [], 'hit', plan) == (selected, key, manifest)
    with pytest.raises(ValueError, match='complete'):
        sample.select_forms(rows[:-1], [], 'hit', plan)


def test_faithfulness_independent_pools_and_aspect_denominators(plan):
    rows, key = [], []
    for name, count in [('B-RAG', 20), ('G-RAG', 8)]:
        for i in range(count):
            uid = f'{name}-{i:02}'
            rows.append({'id_jednostki': uid, 'id_twierdzenia': str(i),
                         'cytowania_generatora': '[]' if i % 2 else '[1]'})
            key.append({'id_jednostki': uid, 'id_twierdzenia': str(i),
                        'id_przebiegu_generatora': name+'-run', 'konfiguracja': name,
                        'grupa': f'article-{i // 2}'})
    selected, selected_key, manifest = sample.select_forms(rows, key, 'wiernosc', plan)
    assert len(selected) == 23 and len(selected_key) == 23
    assert manifest['sampling_frames']['B-RAG']['selected_units'] == 15
    assert manifest['sampling_frames']['G-RAG']['selected_units'] == 8
    assert manifest['sampling_frames']['G-RAG']['shortage'] is True
    assert manifest['aspect_denominators']['G-RAG'] == {'faithfulness': 8, 'citations': 4}
    assert sample.select_forms(rows[::-1], key[::-1], 'wiernosc', plan)[0] == selected
    assert all('grupa' in item for item in selected_key)


def test_zero_eligible_answers_is_a_reported_shortage(plan):
    rows, key, manifest = sample.select_forms([], [], 'wiernosc', plan)
    assert rows == key == []
    for item in manifest['sampling_frames'].values():
        assert item['shortage'] and item['selected_units'] == 0
    assert manifest['aspect_denominators']['B-RAG'] == {'faithfulness': 0, 'citations': 0}


@pytest.mark.parametrize('task,key', [
    ('hit', 'agreement_level'), ('hit', 'undefined_kappa_policy'), ('hit', 'fallback'),
    ('faithfulness', 'criterion'), ('faithfulness', 'undefined_kappa_policy'),
    ('faithfulness', 'fallback')])
def test_approved_status_does_not_hide_missing_decisions(plan, task, key):
    changed = deepcopy(plan)
    changed['acceptance']['status'] = 'approved'
    changed['acceptance'][task][key] = None
    with pytest.raises(ValueError, match='Incomplete'):
        sample.require_protocol(changed)


def test_settled_protocol_binds_exactly_one_measure(plan):
    sample.require_protocol(plan)  # Decisions of 2026-09-11 pass the gate.
    assert plan['acceptance']['hit']['agreement_level'] == 'claim_fragment_pair'
    multi = deepcopy(plan)
    multi['acceptance']['hit']['agreement_level'] = ['claim_fragment_pair', 'hit_at_5']
    multi['acceptance']['hit']['combination_rule_if_multiple_measures'] = None
    with pytest.raises(ValueError, match='combination rule'):
        sample.require_protocol(multi)
