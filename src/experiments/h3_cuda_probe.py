"""Small CUDA apparatus probe with real reset checks; never formal H3 inference."""
from __future__ import annotations

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

import yaml

from src.experiments import h3
from src.experiments.freeze import git, sha256
from src.experiments.h3_cache import cache_failure
from src.generation.verdict import utc_now

PURPOSE = 'h3_cuda_technical_probe'


def json_write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def pilot_claims(spec: dict) -> list[dict]:
    """Reject any input outside the old pilot, irrespective of its file name."""
    def csv_rows(path):
        with Path(path).open(encoding='utf-8-sig', newline='') as handle:
            return {row['id_twierdzenia']: row for row in csv.DictReader(handle)}
    pilot, key = csv_rows(spec['pilot_file']), csv_rows(spec['pilot_key'])
    source = [json.loads(line) for line in Path(spec['claims_file']).read_text().splitlines() if line.strip()]
    claims = []
    for row in source:
        identifier = row['id_twierdzenia']
        if identifier not in pilot or pilot[identifier]['tekst_twierdzenia'] != row['tekst_twierdzenia']:
            raise ValueError('CUDA probe is restricted to unchanged old pilot claims')
        claims.append(dict(id=identifier, text=row['tekst_twierdzenia'],
                           domain=key[identifier]['domains'], group=key[identifier]['url']))
    if len(claims) != spec['claim_count'] or len({r['id'] for r in claims}) != len(claims):
        raise ValueError('Probe claim count/identity mismatch')
    return claims


def prepare(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text())
    if (spec['purpose'] != PURPOSE or type(spec['claim_count']) is not int
            or not 1 <= spec['claim_count'] <= 5 or spec['repetitions'] != 2):
        raise ValueError('Technical probe requires 1–5 old pilot claims, twice')
    claims = pilot_claims(spec)
    directory = Path(spec['output_directory'])
    plan_path = directory / 'inputs.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan['claims'] != claims:
            raise ValueError('Probe claims changed; keep the old run and use a new directory')
        for filename, checksum in plan['provenance']['input_sha256'].items():
            if sha256(Path(filename)) != checksum:
                raise ValueError(f'Probe input changed: {filename}')
        return plan
    import torch
    if not torch.cuda.is_available() or spec['required_gpu'] not in torch.cuda.get_device_name(0):
        raise ValueError(f"This probe requires CUDA on {spec['required_gpu']}; no CPU/MPS fallback")
    # Read the unchanged formal settings, but never invoke its freeze gate or main.
    config = h3.load_config(Path(spec['base_config']))
    config.update(run_id=directory.name, claims_file=spec['claims_file'],
                  claim_count=spec['claim_count'], repetitions=spec['repetitions'], device='cuda:0',
                  journal=str(directory / 'journal.jsonl'), report=str(directory / 'report'))
    config.pop('freeze_manifest')
    retrieval = yaml.safe_load(Path(config['retrieval_config']).read_text())
    from qdrant_client import QdrantClient
    # The real QdrantClient in the L4 probe has close(), not __enter__/__exit__.
    with closing(QdrantClient(url=retrieval['serwer'], trust_env=False)) as client:
        collection = client.get_collection(retrieval['kolekcja'])
        count = client.count(retrieval['kolekcja'], exact=True).count
    revisions = yaml.safe_load(Path('config/zamrozenie.yaml').read_text())['models']
    reference = {
        'collection': {'tryb': 'serwer', 'url': retrieval['serwer'], 'name': retrieval['kolekcja'],
                       'points_count': count, 'hnsw': {k: v for k, v in collection.config.hnsw_config.model_dump().items() if v is not None}},
        'models': {role: {'version': revisions[role]['revision']} for role in ('embedding', 'reranker')},
    }
    files = {path, Path(spec['base_config']), Path(spec['claims_file']), Path(spec['pilot_file']),
             Path(spec['pilot_key']), Path(config['generation_config']), Path(config['retrieval_config']),
             Path('config/zamrozenie.yaml'), *Path('prompts').glob('*.md'), *Path('src').rglob('*.py')}
    plan = {'purpose': PURPOSE, 'prepared_at': utc_now(), 'config': config, 'claims': claims,
            'reference': reference, 'provenance': {'purpose': PURPOSE, 'frozen': False,
            'commit': git(Path.cwd(), 'rev-parse', 'HEAD'),
            'working_tree_dirty': bool(git(Path.cwd(), 'status', '--porcelain')),
            'input_sha256': {str(p): sha256(p) for p in sorted(files)}}}
    directory.mkdir(parents=True, exist_ok=True)
    json_write(plan_path, plan)
    return plan


def probe_report(rows: list[dict], config: dict, claims: list[dict] | None = None) -> dict:
    if (len(rows) != config['claim_count'] or len({r['id_twierdzenia'] for r in rows}) != len(rows)
            or any(len(r['repetitions']) != config['repetitions'] for r in rows)):
        raise ValueError('Probe report needs all planned claim rows and repetition slots')
    if claims is not None:
        if {c['id'] for c in claims} != {r['id_twierdzenia'] for r in rows}:
            raise ValueError('Probe report claim IDs differ from its plan')
    aggregates = h3.latency_summary(rows, config['claim_count'] * config['repetitions'])
    if claims is not None:
        for repetition in range(1, config['repetitions']):
            h3.record_check(rows[0], h3.compare_prefill(rows, claims, config, repetition))
        aggregates = h3.latency_summary(rows, config['claim_count'] * config['repetitions'])
    attempts = [slot[-1] for row in rows for slot in row['repetitions'] if slot]
    warmups = [w for row in rows for w in row['warmups']]
    valid = [a for a in attempts if a['status'] in h3.CLOSED_OUTCOMES and a.get('prompt_metrics')]
    failure = cache_failure(rows)
    expected = config['claim_count'] * config['repetitions']
    return {**aggregates, 'purpose': PURPOSE, 'formal_h3_inference': False, 'expected_measurements': expected,
            'valid_measurements': len(valid), 'complete': aggregates['complete'] and not failure,
            'cache_failure': failure, 'warmups_excluded': len(warmups),
            'warmup_statuses': [w['status'] for w in warmups],
            'stage_medians_ms': {s: v['median'] for s, v in aggregates['all_closed']['stages_ms'].items()} if valid and not failure else {},
            'prompt_metrics': [a['prompt_metrics'] for a in valid],
            'cache_checks': [c for row in rows for c in row.get('cache_checks', [])],
            'limitation': 'Technical check only; three claims have insufficient power for the timing-drop test. Token counts and reset are checked on every request.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.config)
    engine = h3.LocalH3Engine(plan['config'], plan['reference'], require_prompt_cache_control=True)
    try:
        rows = h3.run_measurements(plan['config'], plan['claims'], engine, plan['provenance'], purpose=PURPOSE)
    finally:
        engine.close()
    result = probe_report(rows, plan['config'], plan['claims'])
    json_write(Path(plan['config']['report'] + '.json'), result)
    print(json.dumps({k: result[k] for k in ['complete', 'valid_measurements', 'warmups_excluded', 'cache_failure']}))
    if not result['complete']:
        raise SystemExit('CUDA probe incomplete or invalid; inspect its journal. No H3 inference.')


if __name__ == '__main__':
    main()
