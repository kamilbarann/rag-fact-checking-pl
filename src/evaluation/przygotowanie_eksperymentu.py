"""Prepare repeat references and export an already reviewed split behind explicit gates.

Never call a generator, judge, sampler or index. Original coding files are read only.
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import hashlib
import io
import json
from pathlib import Path

import yaml

from src.evaluation import audyt_zbioru as audit
from src.evaluation.kappa import FIELDS, cohen_kappa, compare
from src.evaluation.wejscia_sedziego import load_demagog_records


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def retained_history_prefix(path, expected):
    """Only appended decisions may follow the historical evidence of the audit."""
    if str(path) != 'docs/decyzje.md':
        return False
    digest = hashlib.sha256()
    for line in Path(path).read_bytes().splitlines(keepends=True):
        digest.update(line)
        if digest.hexdigest() == expected:
            return True
    return False


def reviewed_inputs(spec):
    config = yaml.safe_load(Path(spec['audit_config']).read_text())
    reviewed = json.loads(Path(config['report']).read_text())
    # Verify the existing audit rather than re-running qualification or sampling.
    for path, expected in reviewed['inputs_sha256'].items():
        if (path != reviewed['configuration_path'] and sha(path) != expected
                and not retained_history_prefix(path, expected)):
            raise ValueError(f'Input changed since reviewed audit: {path}')
    for path, expected in reviewed['implementation_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Audited implementation changed: {path}')
    original = reviewed['configuration']
    for key in ('records', 'domains', 'codebook', 'parts', 'prior_samples', 'prior_journal_globs', 'ann_reconstruction', 'outputs'):
        if config[key] != original[key]:
            raise ValueError(f'Reviewed configuration changed: {key}')
    for key in ('reference_policy', 'development_minimum', 'seed', 'status'):
        if config['proposal'][key] != original['proposal'][key]:
            raise ValueError(f'Reviewed split rule changed: {key}')
    if (config['provenance']['assessment_origin'] != 'researcher_independent'
            or not config['provenance']['codebook_version_confirmed']
            or config['provenance']['codebook_version'] != 3):
        raise ValueError('Author declaration and stable codebook v3 are required')
    labels = {}
    for part in config['parts']:
        _, rows = audit.csv_rows(part['coding'])
        values = audit.keyed(rows, part['coding'])
        if labels.keys() & values.keys():
            raise ValueError('Original coding files overlap')
        labels.update(values)
    ids = reviewed['proposal']['ids']
    if {k: len(v) for k, v in ids.items()} != spec['expected_resources']:
        raise ValueError('Reviewed resource sizes differ from the accepted plan')
    records = load_demagog_records(config['records'], labels)
    borderline = set(reviewed['borderline_ids'])
    if len(borderline) != 3 or any(labels[c]['wynik'] != 'graniczne' for c in borderline):
        raise ValueError('Reviewed borderline status changed')
    if any(borderline & set(v) for v in ids.values()):
        raise ValueError('Borderlines are separate from the accepted resources')
    if audit.reference_group({c: labels[c] for c in borderline}, records):
        raise ValueError('Borderline reference-group conflict needs an author decision')
    return config, reviewed, labels, records


def prepare_reference(spec, config, labels):
    blind_path = Path(config['repeat']['output'])
    blind = audit.keyed(audit.csv_rows(blind_path)[1], blind_path)
    manifest = json.loads(blind_path.with_suffix('.manifest.json').read_text())
    if sha(blind_path) != manifest['sample_sha256'] or len(blind) != spec['repeat_expected']:
        raise ValueError('Blind repeat differs from its recorded sample')
    if set(blind) - labels.keys():
        raise ValueError('Repeat claim absent from original coding')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=audit.ROW_COLUMNS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(labels[cid] for cid in blind)
    audit.write_new_files({spec['repeat_reference']: buffer.getvalue().encode('utf-8-sig')})
    return {cid: labels[cid] for cid in blind}


def repeat_status(spec, config, first):
    path = Path(spec['repeat_second'])
    result = {'expected': spec['repeat_expected'], 'present': path.exists(), 'complete': False,
              'first_count': len(first), 'second_count': 0, 'minimum_24h_confirmed': config['repeat']['minimum_24h_confirmed'],
              'origin': config['provenance'], 'reference_sha256': sha(spec['repeat_reference']),
              'acceptance_threshold': None}
    if not path.exists():
        return result
    before = path.read_bytes()
    fields, rows = audit.csv_rows(path)
    second = audit.keyed(rows, path)
    domains = yaml.safe_load(Path(config['domains']).read_text())['domeny']
    errors = {cid: audit.coding_errors(row, domains) for cid, row in second.items()} if fields == audit.ROW_COLUMNS else {'schema': ['unexpected_fields']}
    errors = {cid: reasons for cid, reasons in errors.items() if reasons}
    result.update(second_count=len(second), second_sha256=sha(path),
                  missing_count=len(first.keys() - second.keys()), unexpected_count=len(second.keys() - first.keys()),
                  validation_error_count=len(errors), missing_times=sum(not r.get('czas_sekundy') for r in rows))
    result['complete'] = set(first) == set(second) and not errors
    if result['complete']:
        results = {}
        for field in (*FIELDS, 'domena'):
            pairs = compare(first, second, field)
            kappa, agreement, count = cohen_kappa(pairs)
            results[field] = {'kappa': kappa if kappa == kappa else None,
                'observed_agreement': agreement if agreement == agreement else None, 'n': count,
                'both_blank': sum(not first[c][field] and not second[c][field] for c in first),
                'only_first_nonempty': sum(bool(first[c][field]) and not second[c][field] for c in first),
                'only_second_nonempty': sum(not first[c][field] and bool(second[c][field]) for c in first),
                'first_marginal': dict(collections.Counter(a for a, _ in pairs)),
                'second_marginal': dict(collections.Counter(b for _, b in pairs)),
                'contingency': [{'first': a, 'second': b, 'count': n}
                                for (a, b), n in sorted(collections.Counter(pairs).items())],
                'disagreements': sum(a != b for a, b in pairs)}
        result['agreement'] = results
    assert path.read_bytes() == before, 'Concurrent coding change: retry after completion'
    return result


def publish_export(spec, config, reviewed, labels, records, repeat):
    blockers = []
    if not spec['export_authorized_conditionally']:
        blockers.append('export_not_authorized')
    if not repeat['complete']:
        blockers.append('repeat_not_complete_30_of_30')
    if not repeat['minimum_24h_confirmed']:
        blockers.append('24h_condition_not_confirmed')
    if spec['scope_review'] not in {'article_url_scope_limitation_accepted', 'broader_review_confirmed'}:
        blockers.append('cross_article_scope_review_unresolved')
    status = {'published': False, 'blockers': blockers,
              'resource_counts': spec['expected_resources'], 'borderline_count_separate': 3,
              'audit_sha256': sha(config['report']), 'repeat_reference_sha256': sha(spec['repeat_reference']),
              'decision_history_current_sha256': sha('docs/decyzje.md')}
    if blockers:
        return status
    approved = copy.deepcopy(config)
    approved['proposal']['final_export_approved'] = True
    # Source and implementation hashes above were checked against the actual files.
    # The existing exporter retains its complete destination preflight.
    audit.export(approved, reviewed, labels, records)
    status.update(published=True, outputs_sha256={name: sha(path) for name, path in config['outputs'].items()},
                  second_coding_sha256=repeat['second_sha256'], scope_review=spec['scope_review'])
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config/przygotowanie_eksperymentu.yaml'))
    parser.add_argument('--stage', choices=['prepare', 'export'], default='prepare')
    args = parser.parse_args()
    spec = yaml.safe_load(args.config.read_text())
    config, reviewed, labels, records = reviewed_inputs(spec)
    first = prepare_reference(spec, config, labels)
    result = repeat_status(spec, config, first)
    save_json(spec['repeat_report'], result)
    lines = ['# Stan powtórki kodowania', '', f"Pierwszy odczyt: {len(first)}/30. Drugi: {result['second_count']}/30.",
             f"Kompletny drugi odczyt: {result['complete']}.",
             'Etykiety pozostają niezmienione; puste czasy są brakami. Nie przyjęto progu akceptacji.', '']
    if result['complete']:
        lines += ['| Pole | Kappa | Zgodność | n | Niezgodności |', '|---|---:|---:|---:|---:|']
        for field, v in result['agreement'].items():
            lines.append(f"| {field} | {v['kappa']} | {v['observed_agreement']} | {v['n']} | {v['disagreements']} |")
        lines += ['', 'Pełne macierze i marginesy są w JSON. Pola porównuje się tam, gdzie oba odczyty są niepuste;'
                  ' liczby pól niewypełnionych po zatrzymaniu kwalifikacji podano osobno w JSON.'
                  ' Domeny obejmują niepuste wartości, także brak_domeny.']
    Path(spec['repeat_text_report']).write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if args.stage == 'export':
        exported = publish_export(spec, config, reviewed, labels, records, result)
        save_json(spec['export_status'], exported)
        print(json.dumps({'repeat_complete': result['complete'], **exported}, ensure_ascii=False))
        if not exported['published']:
            raise SystemExit(2)
    else:
        print(f"P1 reference: {len(first)}/30. P2: {result['second_count']}/30; complete={result['complete']}. No labels displayed.")


if __name__ == '__main__':
    main()
