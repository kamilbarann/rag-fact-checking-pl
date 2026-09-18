"""Synthetic guards for the technical mode; not a CUDA execution claim."""
import pytest

from src.experiments import h3
from src.experiments.h3_cuda_probe import PURPOSE, probe_report
from tests.test_h3 import Clock, Engine, config, claims  # noqa: F401


def test_probe_checks_prefill_and_excludes_warmup(config, claims):
    config.update(claim_count=3, repetitions=2)
    clock = Clock()
    engine = Engine(clock)
    rows = h3.run_measurements(config, claims[:3], engine, {}, clock=clock, purpose=PURPOSE)
    report = probe_report(rows, config)
    assert engine.calls == 7
    assert report['complete'] and report['valid_measurements'] == 6
    assert report['warmups_excluded'] == 1 and report['formal_h3_inference'] is False
    assert len(report['prompt_metrics']) == 6
    h3.run_measurements(config, claims[:3], engine, {}, clock=clock, purpose=PURPOSE)
    assert engine.calls == 7


def test_probe_aborts_on_missing_telemetry_and_resume_cannot_erase_it(config, claims):
    config.update(claim_count=3, repetitions=2)
    clock = Clock()
    engine = Engine(clock)
    original = engine.generate
    def missing(*args):
        result = original(*args)
        result['attempts'][0]['raw_response'].pop('h3_prompt')
        return result
    engine.generate = missing
    rows = h3.run_measurements(config, claims[:3], engine, {}, clock=clock, purpose=PURPOSE)
    assert engine.calls == 1
    assert not probe_report(rows, config)['complete']
    assert rows[0]['warmups'][0]['status'] == 'cache_error'
    h3.run_measurements(config, claims[:3], engine, {}, clock=clock, purpose=PURPOSE)
    assert engine.calls == 1


def test_formal_config_still_rejects_three_claims(config, tmp_path):
    import yaml
    config['claim_count'] = 3
    path = tmp_path / 'formal.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        h3.load_config(path)
