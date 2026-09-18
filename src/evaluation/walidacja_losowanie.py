"""Approved final review sampling; locked until protocol and Git freeze exist.

Never reads judge ratings or selects by generator verdict correctness. Pure
selection functions are tested on synthetic frames, without drawing final IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from collections import Counter
from pathlib import Path

import yaml

from src.evaluation.walidacja_sedziego import FAITHFULNESS_FIELDS, packed, prepare_forms, write_forms
from src.experiments.freeze import verify_freeze


def require_protocol(plan: dict) -> None:
    acceptance = plan['acceptance']
    if acceptance['status'] != 'approved':
        raise ValueError('Judge acceptance protocol is pending; final sampling is blocked')
    required = {'hit': ('agreement_level', 'undefined_kappa_policy', 'fallback'),
                'faithfulness': ('criterion', 'undefined_kappa_policy', 'fallback')}
    for task, keys in required.items():
        if any(not acceptance[task].get(key) for key in keys):
            raise ValueError(f'Incomplete acceptance decisions: {task}')
    levels = acceptance['hit']['agreement_level']
    if isinstance(levels, list) and len(levels) > 1 and not acceptance['hit'].get('combination_rule_if_multiple_measures'):
        raise ValueError('Multiple H2 criteria require an explicit combination rule')
    if (plan['population'] != 'main_test_only' or plan['sampling_replacement'] is not False
            or plan['generator'] != 'random.Random.sample' or plan['rng'] != 'MT19937'):
        raise ValueError('Final review must use the approved population and sampling method')


def select_forms(rows: list[dict], key: list[dict], task: str, plan: dict) -> tuple[list[dict], list[dict], dict]:
    if len({r['id_jednostki'] for r in rows}) != len(rows):
        raise ValueError('Duplicate review unit')
    selected, frames = [], {}
    if task == 'hit':
        counts = Counter(r['id_twierdzenia'] for r in rows)
        if (len(counts) != plan['expected_claims']
                or any(n != plan['hit']['all_candidates_per_claim'] for n in counts.values())):
            raise ValueError('H2 needs the complete claim population and all 20 candidate pairs')
        frame = sorted(counts)
        ids = random.Random(plan['hit']['seed']).sample(frame, plan['hit']['claims'])
        selected = [r for r in rows if r['id_twierdzenia'] in set(ids)]
        if len(selected) != plan['hit']['expected_pairs']:
            raise ValueError('H2 selected pair count differs from the approved plan')
        frames['H2'] = {'population_units': len(frame), 'selected_units': len(ids),
                        'seed': plan['hit']['seed'], 'selected_claims_draw_order': ids,
                        'frame_sha256': hashlib.sha256(packed(frame).encode()).hexdigest()}
    elif task == 'wiernosc':
        by_unit = {r['id_jednostki']: r for r in rows}
        if len(key) != len(by_unit) or {k['id_jednostki'] for k in key} != set(by_unit):
            raise ValueError('Faithfulness private identity mapping is incomplete')
        if set(k['konfiguracja'] for k in key) - set(plan['faithfulness']['configurations']):
            raise ValueError('Unexpected generator configuration in the sampling population')
        for name, spec in plan['faithfulness']['configurations'].items():
            frame = sorted((k for k in key if k['konfiguracja'] == name),
                           key=lambda k: (k['id_przebiegu_generatora'], k['id_twierdzenia']))
            chosen = random.Random(spec['seed']).sample(frame, min(spec['responses'], len(frame)))
            selected.extend(by_unit[k['id_jednostki']] for k in chosen)
            frames[name] = {'population_units': len(frame), 'selected_units': len(chosen),
                            'requested_units': spec['responses'], 'seed': spec['seed'],
                            'shortage': len(frame) < spec['responses'],
                            'frame_sha256': hashlib.sha256(packed(frame).encode()).hexdigest(),
                            'selected_units_draw_order': [k['id_jednostki'] for k in chosen]}
    else:
        raise ValueError('Unknown review task')
    selected.sort(key=lambda row: row['id_jednostki'])
    selected_ids = {r['id_jednostki'] for r in selected}
    private = [k for k in key if k['id_jednostki'] in selected_ids]
    aspects = {}
    if task == 'wiernosc':
        for name in plan['faithfulness']['configurations']:
            ids = {k['id_jednostki'] for k in private if k['konfiguracja'] == name}
            forms = [r for r in selected if r['id_jednostki'] in ids]
            aspects[name] = {'faithfulness': len(forms), 'citations': sum(bool(json.loads(r['cytowania_generatora'])) for r in forms)}
    return selected, private, {'selection': 'approved_final_sample_without_replacement',
        'sampling_frames': frames, 'aspect_denominators': aspects,
        'rng': plan['rng'], 'python': platform.python_version(),
        'uncertainty_group': 'demagog_article_url',
        'selection_uses_judge_ratings': False, 'selection_uses_verdict_correctness': False}


def export_final(plan_path: Path, task: str, destination: Path) -> dict:
    plan = yaml.safe_load(plan_path.read_text(encoding='utf-8'))
    require_protocol(plan)  # Before any final cases or generator outputs are read.
    root = Path.cwd()
    frozen = verify_freeze(root, Path(plan['freeze_manifest']))
    if str(plan_path.resolve().relative_to(root)) not in frozen['files']:
        raise ValueError('Sampling protocol must belong to the frozen configuration')
    path = Path(plan['evaluation_config'])
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if (config['czesc'] != 'testowa' or config['konfiguracja_zamrozona'] is not True
            or config['twierdzenia'] != plan['population_claims_file']):
        raise ValueError('Final review requires the frozen main-test population')
    from src.evaluation.wejscia_sedziego import load_planned_claims
    if len(load_planned_claims(config['twierdzenia'])) != plan['expected_claims']:
        raise ValueError('Final review population count differs from the approved plan')
    rows, private_key, inputs = prepare_forms(config, task, allow_empty=task == 'wiernosc')
    selected, private_key, metadata = select_forms(rows, private_key, task, plan)
    metadata.update(protocol_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                    frozen_commit=frozen['commit'], original_frame_units=len(rows))
    inputs.update({str(plan_path), str(path)})
    return write_forms(config, task, destination, selected, private_key, inputs,
                       metadata=metadata, fieldnames=list(rows[0]) if rows else FAITHFULNESS_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('config/walidacja_sedziego.yaml'))
    parser.add_argument('--zadanie', choices=['hit', 'wiernosc'], required=True)
    parser.add_argument('--wyjscie', type=Path, required=True)
    args = parser.parse_args()
    result = export_final(args.plan, args.zadanie, args.wyjscie)
    print(f"{result['units']} units, {result['claims']} claims -> {args.wyjscie}")


if __name__ == '__main__':
    main()
