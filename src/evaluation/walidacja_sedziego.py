"""Export blind review forms from verified inputs; never sample or call a model.

H2 rows are claim–fragment pairs. Faithfulness rows are generator responses.
The exporter deliberately never reads judge journals or their labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from src.evaluation.dzienniki import read_journal
from src.evaluation.wejscia_sedziego import (
    faithfulness_rows, hit_rows, load_reference_records,
)

FAITHFULNESS_FIELDS = ['id_jednostki', 'id_twierdzenia', 'twierdzenie',
    'odpowiedz_generatora', 'werdykt_generatora', 'uzasadnienie_generatora',
    'cytowania_generatora', 'odwzorowanie_numerow', 'fragmenty_w_kolejnosci_generatora',
    'bez_tresci_nieuzrodlowionych_badacz', 'cytowania_poprawne_badacz', 'uwagi_badacza']


def packed(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def hit_form(rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        if not row.get('uzasadnienie_demagoga'):
            raise ValueError('H2 manual review requires the Demagog justification')
        # Stable ID order hides dense/cross-encoder rank without another draw.
        for fragment in sorted(row['pula'], key=lambda f: f['id_fragmentu']):
            result.append({
                'id_jednostki': packed([row['id_twierdzenia'], fragment['id_fragmentu']]),
                'id_twierdzenia': row['id_twierdzenia'],
                'id_fragmentu': fragment['id_fragmentu'],
                'twierdzenie': row['tekst_twierdzenia'],
                'adres_opracowania': row['grupa'],
                'werdykt_demagoga': row['werdykt_demagoga'],
                'uzasadnienie_demagoga': row['uzasadnienie_demagoga'],
                'fragment': packed(fragment),
                'trafny_badacz': '', 'uwagi_badacza': '',
            })
    return result


def faithfulness_form(rows: list[dict], records: dict, configuration: str) -> list[dict]:
    result = []
    for row in rows:
        source = records[row['id_twierdzenia']]
        raw = source['odpowiedz_surowa']
        if not isinstance(raw, str) or not raw:
            raise ValueError('Manual review requires the exact recorded response text')
        result.append({
            'id_jednostki': 'review-' + hashlib.sha256(packed([row['id_przebiegu_generatora'], row['id_twierdzenia']]).encode()).hexdigest(),
            'id_twierdzenia': row['id_twierdzenia'],
            'twierdzenie': row['tekst_twierdzenia'],
            'odpowiedz_generatora': raw,
            'werdykt_generatora': row['werdykt'],
            'uzasadnienie_generatora': row['uzasadnienie'],
            'cytowania_generatora': packed(row['cytowania']),
            'odwzorowanie_numerow': packed(row['odwzorowanie_numerow']),
            'fragmenty_w_kolejnosci_generatora': packed(row['fragmenty']),
            'bez_tresci_nieuzrodlowionych_badacz': '',
            'cytowania_poprawne_badacz': '', 'uwagi_badacza': '',
        })
    return result


def prepare_forms(config: dict, task: str, *, allow_empty: bool = False) -> tuple[list[dict], list[dict], set[str]]:
    if config.get('czesc') == 'testowa' and not config.get('konfiguracja_zamrozona'):
        raise ValueError('Test-part review export requires the actual configuration freeze')
    references = load_reference_records(config)
    inputs = {config['twierdzenia'], config['rekordy']}
    private_key = []
    if task == 'hit':
        evidence = config['zadania']['hit']['wejscie']
        inputs.add(evidence)
        rows = hit_form(hit_rows(evidence, references))
    elif task == 'wiernosc':
        rows = []
        for name in config['zadania']['wiernosc']['konfiguracje']:
            spec = config['konfiguracje'][name]
            verified = faithfulness_rows(spec['dziennik'], spec['id_przebiegu'],
                                         spec['dowody'], references, name)
            view = read_journal(spec['dziennik'], spec['id_przebiegu'])
            forms = faithfulness_form(verified, view.records, name)
            rows.extend(forms)
            private_key.extend({'id_jednostki': form['id_jednostki'],
                                'id_twierdzenia': item['id_twierdzenia'],
                                'id_przebiegu_generatora': item['id_przebiegu_generatora'],
                                'konfiguracja': name, 'grupa': item['grupa']}
                               for form, item in zip(forms, verified))
            inputs.update([spec['dziennik'], spec['dowody']])
    else:
        raise ValueError('Unknown review task')
    rows.sort(key=lambda row: row['id_jednostki'])
    if (not rows and not allow_empty) or len({r['id_jednostki'] for r in rows}) != len(rows):
        raise ValueError('Review units must be nonempty and unique')
    return rows, private_key, inputs


def write_forms(config: dict, task: str, destination: Path, rows: list[dict],
                private_key: list[dict], inputs: set[str], *, metadata: dict | None = None,
                fieldnames: list[str] | None = None) -> dict:
    manifest_path = destination.with_suffix('.manifest.json')
    key_path = destination.with_suffix('.klucz.jsonl')
    if any(p.exists() for p in (destination, manifest_path, key_path)):
        raise FileExistsError('Review output exists; never overwrite human annotations')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else fieldnames, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    if private_key:
        key_path.write_text(''.join(packed(r) + '\n' for r in private_key), encoding='utf-8')
    manifest = {
        'task': task, 'part': config.get('czesc'),
        'selection': 'all_units_of_explicit_input_plan_no_sampling',
        'unit': 'claim_fragment_pair' if task == 'hit' else 'generator_response',
        'units': len(rows), 'claims': len({r['id_twierdzenia'] for r in rows}),
        'judge_labels_in_form': False, 'human_labels_filled': False,
        'generator_identity_in_form': False, 'ranking_position_in_form': False,
        'private_key': str(key_path) if private_key else None,
        'input_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(inputs)},
        'form_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    manifest.update(metadata or {})
    manifest_path.write_text(packed(manifest) + '\n', encoding='utf-8')
    return manifest


def export(config: dict, task: str, destination: Path) -> dict:
    rows, private_key, inputs = prepare_forms(config, task)
    return write_forms(config, task, destination, rows, private_key, inputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--zadanie', choices=['hit', 'wiernosc'], required=True)
    parser.add_argument('--wyjscie', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    result = export(config, args.zadanie, args.wyjscie)
    print(f"{result['units']} units, {result['claims']} claims -> {args.wyjscie}")


if __name__ == '__main__':
    main()
