"""Repeat integrity and export gates; no researcher labels or models in tests."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from src.evaluation import przygotowanie_eksperymentu as preparation
from tests.test_audyt_zbioru import label, write_csv


@pytest.fixture
def repeat(tmp_path):
    # The fixture is deliberately shuffled to catch a positional label join.
    labels = {str(i): label(str(i), A='nie', domena='', B='', C1='', C2='', C3='', C4='',
                           wynik='nie_spelnia', czas_sekundy='') if i % 2 else label(str(i))
              for i in range(30)}
    blind = tmp_path / 'blind.csv'
    write_csv(blind, [{'id_twierdzenia': str(i), 'tekst_twierdzenia': 'Synthetic only'}
                     for i in reversed(range(30))])
    blind.with_suffix('.manifest.json').write_text(json.dumps({'sample_sha256': preparation.sha(blind)}))
    domains = tmp_path / 'domains.yaml'
    domains.write_text(yaml.safe_dump({'domeny': ['zdrowie_publiczne']}))
    spec = {'repeat_expected': 30, 'repeat_reference': str(tmp_path/'p1.csv'),
            'repeat_second': str(tmp_path/'p2.csv')}
    config = {'repeat': {'output': str(blind), 'minimum_24h_confirmed': False},
              'domains': str(domains), 'provenance': {'assessment_origin': 'researcher_independent'}}
    first = preparation.prepare_reference(spec, config, labels)
    return spec, config, first


def test_reference_joins_by_id_preserves_original_values_and_is_idempotent(repeat):
    spec, config, first = repeat
    fields, rows = preparation.audit.csv_rows(spec['repeat_reference'])
    assert fields == preparation.audit.ROW_COLUMNS
    assert [row['id_twierdzenia'] for row in rows] == list(reversed([str(i) for i in range(30)]))
    assert preparation.audit.keyed(rows, 'test') == first
    before = Path(spec['repeat_reference']).read_bytes()
    preparation.prepare_reference(spec, config, dict(reversed(list(first.items()))))
    assert Path(spec['repeat_reference']).read_bytes() == before
    first['0']['czas_sekundy'] = '9'
    with pytest.raises(FileExistsError, match='overwrite'):
        preparation.prepare_reference(spec, config, first)
    assert Path(spec['repeat_reference']).read_bytes() == before


@pytest.mark.parametrize('size', [0, 15, 29])
def test_incomplete_repeat_never_computes_agreement_or_writes_p2(repeat, size):
    spec, config, first = repeat
    path = Path(spec['repeat_second'])
    if size:
        write_csv(path, list(first.values())[:size])
    before = path.read_bytes() if size else None
    result = preparation.repeat_status(spec, config, first)
    assert result['second_count'] == size and result['complete'] is False
    assert 'agreement' not in result
    assert (path.read_bytes() if size else None) == before
    assert path.exists() == bool(size)


@pytest.mark.parametrize('bom', [True, False])
def test_complete_repeat_computes_disagreements_without_relabeling(repeat, bom):
    spec, config, first = repeat
    second = copy.deepcopy(first)
    # First: 15 yes/15 no. Second: 14 yes/16 no, one valid changed A/B/C path.
    # Po=29/30, Pe=(15*14+15*16)/900=1/2, kappa=(29/30-1/2)/(1/2)=14/15.
    second['0'] = label('0', A='nie', domena='', B='', C1='', C2='', C3='', C4='', wynik='nie_spelnia')
    path = Path(spec['repeat_second'])
    write_csv(path, list(second.values()))
    if not bom:
        path.write_bytes(path.read_bytes().removeprefix(b'\xef\xbb\xbf'))
    before = path.read_bytes()
    result = preparation.repeat_status(spec, config, first)
    assert result['complete'] is True
    assert result['agreement']['wynik']['kappa'] == pytest.approx(14/15)
    assert result['agreement']['wynik']['disagreements'] == 1
    assert result['missing_times'] == 30 and result['acceptance_threshold'] is None
    assert result['minimum_24h_confirmed'] is False
    assert path.read_bytes() == before and first['0']['wynik'] == 'spelnia'


def test_wrong_ids_and_invalid_abc_are_not_a_complete_repeat(repeat):
    spec, config, first = repeat
    rows = copy.deepcopy(list(first.values()))
    rows[0]['id_twierdzenia'] = 'unexpected'
    rows[1]['wynik'] = 'nie_spelnia'  # Still A+B+C=yes.
    write_csv(Path(spec['repeat_second']), rows)
    result = preparation.repeat_status(spec, config, first)
    assert not result['complete'] and 'agreement' not in result
    assert result['missing_count'] == result['unexpected_count'] == result['validation_error_count'] == 1


def test_historical_decision_exception_is_append_only_and_path_specific(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('docs').mkdir()
    path = Path('docs/decyzje.md')
    path.write_text('Original decision\n')
    baseline = preparation.sha(path)
    path.write_text('Original decision\nNew decision\n')
    assert preparation.retained_history_prefix(str(path), baseline)
    other = Path('docs/other.md')
    other.write_bytes(path.read_bytes())
    assert not preparation.retained_history_prefix(str(other), baseline)
    path.write_text('Edited decision\nNew decision\n')
    assert not preparation.retained_history_prefix(str(path), baseline)


@pytest.mark.parametrize('missing', ['approval', 'complete', '24h', 'scope', None])
def test_export_requires_all_gates_and_preserves_audited_assignment(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(preparation, 'sha', lambda path: 'checked-sha')
    calls = []
    monkeypatch.setattr(preparation.audit, 'export', lambda *args: calls.append(args))
    config = {'proposal': {'final_export_approved': False}, 'report': 'audit.json', 'outputs': {'test': 'test.jsonl'}}
    spec = {'export_authorized_conditionally': missing != 'approval',
            'scope_review': 'pending' if missing == 'scope' else 'article_url_scope_limitation_accepted',
            'expected_resources': {'main_development': 40, 'main_test': 77}, 'repeat_reference': 'p1.csv'}
    second = {'complete': missing != 'complete', 'minimum_24h_confirmed': missing != '24h', 'second_sha256': 'original'}
    reviewed, labels, records = {'proposal': 'original'}, {}, {}
    result = preparation.publish_export(spec, config, reviewed, labels, records, second)
    assert result['published'] == (missing is None)
    assert len(calls) == (missing is None)
    assert config['proposal']['final_export_approved'] is False
    if calls:
        assert calls[0][0]['proposal']['final_export_approved'] is True
        assert calls[0][1] is reviewed
        assert result['second_coding_sha256'] == 'original'
