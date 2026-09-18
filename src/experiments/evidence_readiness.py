"""Verify existing shared evidence and pin its hashes, only after approved export.

No index queries, model calls or changes to selection rules. The build command
remains src.pipeline.dowody. All resources pass before configuration is changed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from src.evaluation.przygotowanie_eksperymentu import sha
from src.evaluation.wejscia_sedziego import hit_rows, load_reference_records
from src.pipeline.config import load_config as load_pipeline
from src.pipeline.dowody import EvidenceFile, load_config as load_evidence


def verify_header(header, build, retrieval):
    expected = {'id_dowodow': build['id_dowodow'], 'claims_file': build['claims_file'],
                'claims_sha256': sha(build['claims_file']), 'na_serwerze': True}
    expected.update({key: retrieval[key] for key in (
        'pula_kandydatow', 'do_promptu', 'max_fragmentow_z_dokumentu',
        'kolekcja', 'serwer', 'hnsw_ef', 'reranking', 'urzadzenie')})
    if any(header.get(key) != value for key, value in expected.items()):
        raise ValueError('Evidence header differs from the approved inputs or retrieval configuration')


def pin(spec):
    exported = json.loads(Path(spec['export_status']).read_text())
    if not exported['published'] or exported['blockers']:
        raise ValueError('Evidence requires a completed approved export')
    audit = yaml.safe_load(Path(spec['audit_config']).read_text())
    for key, expected in exported['outputs_sha256'].items():
        if sha(audit['outputs'][key]) != expected:
            raise ValueError(f'Exported resource changed: {key}')
    manifest = {'export_status_sha256': sha(spec['export_status']), 'resources': {}}
    pending = {}
    fragments = {}
    for resource in spec['evidence_resources']:
        evaluation = yaml.safe_load(Path(resource['evaluation']).read_text())
        build = load_evidence(resource['build'])
        if evaluation['twierdzenia'] != build['claims_file'] or build['claims_file'] != audit['outputs'][resource['output_key']]:
            raise ValueError('Evidence and evaluation must use the approved resource path')
        references = load_reference_records(evaluation)
        if len(references) != resource['expected']:
            raise ValueError('Evidence resource has the wrong number of planned claims')
        evidence = EvidenceFile(build['plik'])
        retrieval = yaml.safe_load(Path(build['wyszukiwanie']).read_text())
        verify_header(evidence.header, build, retrieval)
        rows = hit_rows(build['plik'], references)
        for row in rows:
            for fragment in row['pula']:
                fid = fragment['id_fragmentu']
                if fid in fragments and fragments[fid] != fragment:
                    raise ValueError('A permanent fragment differs across resources')
                fragments[fid] = fragment
        checksum = sha(build['plik'])
        for name, item in evaluation['konfiguracje'].items():
            path = Path(item['config'])
            pipeline = load_pipeline(path)
            if pipeline['claims_file'] != build['claims_file'] or pipeline['configuration_name'] != name:
                raise ValueError('Producer differs from its evaluation plan')
            if pipeline['retrieval']['enabled']:
                if item['dowody'] != build['plik'] or pipeline['retrieval']['dowody'] != build['plik']:
                    raise ValueError('RAG producers must share the evidence file')
                if pipeline['retrieval']['dowody_sha256'] not in {None, checksum}:
                    raise ValueError('Previously pinned evidence changed; no silent repinning')
                text = path.read_text()
                patched, count = re.subn(r'(?m)^(\s+dowody_sha256:) (?:null|[0-9a-f]{64})$',
                                         lambda m: f'{m[1]} {checksum}', text)
                if count != 1:
                    raise ValueError('Expected a single evidence checksum field')
                pending[path] = patched
        manifest['resources'][resource['output_key']] = {
            'claims': len(rows), 'pairs': sum(len(row['pula']) for row in rows),
            'claims_file': build['claims_file'], 'claims_sha256': sha(build['claims_file']),
            'evidence_file': build['plik'], 'evidence_sha256': checksum,
            'retrieval_config': build['wyszukiwanie'], 'retrieval_sha256': sha(build['wyszukiwanie'])}
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    output = Path(spec['evidence_manifest'])
    if output.exists() and output.read_text() != content:
        raise ValueError('Existing evidence manifest differs; no silent replacement')
    # Every input has passed. A partial interruption is safe to resume: hashes
    # can only move from null to this same value, never to a different evidence.
    for path, text in pending.items():
        if path.read_text() != text:
            path.write_text(text)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config/przygotowanie_eksperymentu.yaml'))
    args = parser.parse_args()
    result = pin(yaml.safe_load(args.config.read_text()))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
