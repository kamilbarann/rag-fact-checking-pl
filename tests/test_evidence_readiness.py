"""Pin complete synthetic evidence, never a partial intersection or a changed pool."""
import json
from pathlib import Path

import pytest
import yaml

from src.experiments import evidence_readiness as readiness
from src.pipeline.contracts import RetrievalContractError
from tests.test_integracja_ewaluacji import recorded_experiment  # noqa: F401


@pytest.fixture
def prepared(recorded_experiment, tmp_path):
    config, ids, _, _ = recorded_experiment
    evaluation = tmp_path/'evaluation.yaml'
    evaluation.write_text(yaml.safe_dump(config))
    evidence = Path(config['zadania']['hit']['wejscie'])
    retrieval = yaml.safe_load(Path('config/wyszukiwanie.yaml').read_text())
    build = {'id_dowodow': 'synthetic-evidence', 'claims_file': config['twierdzenia'],
             'plik': str(evidence), 'wyszukiwanie': 'config/wyszukiwanie.yaml'}
    build_path = tmp_path/'build.yaml'
    build_path.write_text(yaml.safe_dump(build))
    rows = [json.loads(line) for line in evidence.read_text().splitlines()]
    rows[0].update({key: retrieval[key] for key in ('serwer', 'kolekcja', 'hnsw_ef', 'reranking', 'urzadzenie')})
    rows[0].update(na_serwerze=True, claims_file=config['twierdzenia'],
                   claims_sha256=readiness.sha(config['twierdzenia']))
    evidence.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    pipelines = []
    for item in config['konfiguracje'].values():
        path = Path(item['config'])
        cfg = yaml.safe_load(path.read_text())
        cfg['retrieval']['dowody_sha256'] = None
        path.write_text(yaml.safe_dump(cfg))
        pipelines.append(path)
    audit = tmp_path/'audit.yaml'
    audit.write_text(yaml.safe_dump({'outputs': {'development': config['twierdzenia']}}))
    status = tmp_path/'export.json'
    status.write_text(json.dumps({'published': True, 'blockers': [],
        'outputs_sha256': {'development': readiness.sha(config['twierdzenia'])}}))
    spec = {'audit_config': str(audit), 'export_status': str(status),
            'evidence_manifest': str(tmp_path/'manifest.json'),
            'evidence_resources': [{'evaluation': str(evaluation), 'build': str(build_path),
                                    'output_key': 'development', 'expected': 2}]}
    return spec, evidence, pipelines


def test_full_evidence_pins_only_rag_and_is_repeatable(prepared):
    spec, evidence, pipelines = prepared
    result = readiness.pin(spec)
    assert result['resources']['development']['pairs'] == 40
    for path in pipelines:
        cfg = yaml.safe_load(path.read_text())
        assert cfg['retrieval']['dowody_sha256'] == (readiness.sha(evidence) if cfg['retrieval']['enabled'] else None)
    assert readiness.pin(spec) == result


@pytest.mark.parametrize('damage', ['export', 'header', 'pool', 'selection'])
def test_bad_input_leaves_all_configuration_and_manifest_untouched(prepared, damage):
    spec, evidence, pipelines = prepared
    before = {path: path.read_bytes() for path in pipelines}
    rows = [json.loads(line) for line in evidence.read_text().splitlines()]
    if damage == 'export':
        Path(spec['export_status']).write_text(json.dumps({'published': False, 'blockers': ['repeat']}))
    elif damage == 'header':
        rows[0]['hnsw_ef'] = 64
    elif damage == 'pool':
        rows[1]['kandydaci'].pop()
    else:
        rows[1]['wybrane']['gesty_reranking'].reverse()
    evidence.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises((ValueError, RetrievalContractError)):
        readiness.pin(spec)
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not Path(spec['evidence_manifest']).exists()


def test_rebuilt_pool_cannot_silently_replace_a_pinned_file(prepared):
    spec, evidence, pipelines = prepared
    readiness.pin(spec)
    before = {path: path.read_bytes() for path in pipelines}
    evidence.write_text(evidence.read_text() + '\n')
    with pytest.raises(ValueError, match='no silent repinning'):
        readiness.pin(spec)
    assert all(path.read_bytes() == data for path, data in before.items())
