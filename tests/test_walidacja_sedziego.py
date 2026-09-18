"""Blind review exports from real reader contracts and synthetic producer data."""
import csv
import json
from pathlib import Path

import pytest

from src.evaluation import walidacja_sedziego as review
from tests.test_integracja_ewaluacji import recorded_experiment  # noqa: F401


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def test_hit_join_uses_pair_identity_and_hides_ranks_and_judge(recorded_experiment, tmp_path):
    config, ids, _, judge = recorded_experiment
    path = tmp_path / 'hit.csv'
    report = review.export(config, 'hit', path)
    rows = read(path)
    assert report['units'] == 40 and report['claims'] == 2
    assert len({r['id_jednostki'] for r in rows}) == 40
    for cid, letter in zip(ids, 'AB'):
        group = [r for r in rows if r['id_twierdzenia'] == cid]
        assert len(group) == 20
        assert {r['uzasadnienie_demagoga'] for r in group} == {f'Referencyjne uzasadnienie {letter}.'}
        assert [r['id_fragmentu'] for r in group] == sorted(r['id_fragmentu'] for r in group)
    assert not any(judge.calls)
    assert all(r['trafny_badacz'] == '' for r in rows)
    assert not {'rownowazny', 'ocena_kosinusowa', 'ocena_rerankera', 'pozycja'} & rows[0].keys()
    assert not {'ocena_kosinusowa', 'ocena_rerankera'} & json.loads(rows[0]['fragment']).keys()
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        review.export(config, 'hit', path)
    assert path.read_bytes() == original


def test_faithfulness_exact_answer_citations_and_blind_generator(recorded_experiment, tmp_path):
    config, _, outputs, judge = recorded_experiment
    path = tmp_path / 'faith.csv'
    report = review.export(config, 'wiernosc', path)
    rows = read(path)
    key = {r['id_jednostki']: r for r in map(json.loads, Path(report['private_key']).read_text().splitlines())}
    assert len(rows) == 4 and len(key) == 4
    for row in rows:
        link = key[row['id_jednostki']]
        source = next(r for r in outputs[link['konfiguracja']] if r['id_twierdzenia'] == row['id_twierdzenia'])
        assert row['odpowiedz_generatora'] == source['odpowiedz_surowa']
        assert json.loads(row['cytowania_generatora']) == source['cytowania']
        assert json.loads(row['odwzorowanie_numerow']) == source['odwzorowanie_numerow']
        assert [f['id_fragmentu'] for f in json.loads(row['fragmenty_w_kolejnosci_generatora'])] == list(source['odwzorowanie_numerow'].values())
        assert not {'konfiguracja', 'id_przebiegu_generatora', 'ocena', 'model'} & row.keys()
        assert row['bez_tresci_nieuzrodlowionych_badacz'] == row['cytowania_poprawne_badacz'] == ''
    assert not judge.calls


def test_export_refuses_incomplete_generation(recorded_experiment, tmp_path):
    config, _, _, _ = recorded_experiment
    source = Path(config['konfiguracje']['B-RAG']['dziennik'])
    source.write_text('\n'.join(source.read_text().splitlines()[:-1]) + '\n')
    with pytest.raises(ValueError, match='Incomplete'):
        review.export(config, 'wiernosc', tmp_path / 'form.csv')
    assert not (tmp_path / 'form.csv').exists()
