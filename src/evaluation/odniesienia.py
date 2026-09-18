"""Offline false-refutation report for the separate, all-true reference group.

Uses the existing journal reader, denominator and bootstrap implementation.
Does not run H1 comparisons, H2, a judge or a generator.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.evaluation import metryki as metrics, raporty, statystyka
from src.evaluation.wejscia_sedziego import load_reference_records


def build_report(views, reference, groups, stats):
    if not reference or set(reference.values()) != {metrics.POTWIERDZONE}:
        raise ValueError('The reference group must contain only true claims')
    raporty._groups(groups, reference)
    result = {'task': 'odniesienia', 'resource': 'reference_group',
              'planned_count': len(reference), 'complete': bool(views), 'configurations': {}}
    for name, view in views.items():
        coverage = view.coverage(reference) if view else raporty._missing_coverage(reference)
        rows = metrics.normalized_verdict_rows(view, reference) if view else []
        observations = {row['id_twierdzenia']: row for row in rows}
        if coverage['complete'] and set(observations) != set(reference):
            raise ValueError('Closed reference outcomes must cover the entire plan')
        result['configurations'][name] = {
            'coverage': coverage, 'observations': observations,
            'run_header': view.header if view else None,
            'journal_diagnostics': view.diagnostics if view else None,
            'false_refutations': sum(row['werdykt'] == metrics.OBALONE for row in rows),
            'denominator': len(rows),
            'abstentions': sum(row['werdykt'] == metrics.NIEROZSTRZYGNIETE for row in rows),
            'structural_errors': sum(row['status'] == 'structural_error' for row in rows),
            'metrics': {'falszywe obalenia': raporty._estimate(
                observations, metrics.false_refutation_rate, groups, stats, coverage['complete'])}}
        result['complete'] &= coverage['complete']
    return result


def run_report(config):
    metrics.guard_test_part(config)
    if config.get('zasob') != 'grupa_odniesienia' or config.get('zadania'):
        raise ValueError('Use the dedicated reference configuration without judge tasks')
    stats = statystyka.load_config(config['statystyka'])
    references = {}
    try:
        references = load_reference_records(config)
        if len(references) != config['oczekiwane_twierdzenia']:
            raise ValueError('Reference plan differs from its approved count')
        report = build_report(raporty._load_views(config, references),
                              {cid: row['verdict_mapped'] for cid, row in references.items()},
                              {cid: row['grupa'] for cid, row in references.items()}, stats)
    except (FileNotFoundError, ValueError) as error:
        report = {'task': 'odniesienia', 'resource': 'reference_group', 'complete': False,
                  'status': 'input_error', 'planned_count': len(references),
                  'blockers': [f'{type(error).__name__}: {error}']}
    report.update(part=config['czesc'], provenance=raporty._provenance(config),
                  statistics={'n_resamples': stats.n_resamples, 'seed': stats.seed,
                              'confidence_level': stats.confidence_level})
    raporty._write_report(report, config['raporty']['odniesienia'])
    print(f"Reference report: complete={report['complete']}; {config['raporty']['odniesienia']}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config/ewaluacja_odniesienia.yaml'))
    args = parser.parse_args()
    run_report(yaml.safe_load(args.config.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
