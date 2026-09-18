"""Transfer failures must stop before import; this does not test CUDA."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from notebooks import colab_probe_vscode as probe


def test_released_bundle_and_measurement_cells_are_unchanged():
    path = Path('data/runs') / probe.BUNDLE_NAME
    if not path.exists():
        pytest.skip('Released local artifact is not committed')
    manifest = probe.verified_bundle(path, probe.BUNDLE_SHA256)
    with zipfile.ZipFile(path) as archive:
        for name in ('config/h3.yaml', 'config/proba_c/h3_cuda.yaml',
                     'src/experiments/h3_server.py', 'src/experiments/h3_cache.py',
                     'src/experiments/h3_cuda_probe.py', 'notebooks/colab_pipeline.py'):
            # This release is immutable. Subsequent protocol/configuration
            # changes are not silently inserted into an already issued ZIP.
            assert hashlib.sha256(archive.read(name)).hexdigest() == manifest['input_sha256'][name]
    assert manifest['purpose'] == 'technical_pilot_C_only_not_a_frozen_checkout'


def test_generated_notebook_has_no_formal_execution_or_browser_transfer():
    notebook = probe.build()
    # The researcher can save execution outputs or add a GPU diagnostic cell.
    # Test the generated execution surface; do not overwrite the working notebook.
    scripts = [ ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    for script in scripts:
        # Unchanged original Qdrant cell contains shell magics.
        ast.parse('\n'.join('pass' if line.startswith('!') else line for line in script.splitlines()))
        assert 'files.upload' not in script and 'files.download' not in script
        assert 'drive.mount' not in script
        assert 'src.experiments.h3 --config' not in script
        assert 'src.pipeline.przebieg' not in script
        assert 'src.index.kontrola' not in script
    assert sum('"src.experiments.h3_cuda_probe"' in s for s in scripts) == 1
    assert 'package_logs' in scripts[-1]


def test_partial_upload_does_not_create_import_directory(tmp_path):
    source, target = tmp_path / 'uploads', tmp_path / 'import'
    source.mkdir()
    checksums = {name: hashlib.sha256(name.encode()).hexdigest() for name in probe.EXPORT_SHA256}
    for name in checksums:
        (source / name).write_text(name)
    (source / 'ladunki.jsonl.gz').write_text('truncated')
    with pytest.raises(RuntimeError, match='suma'):
        probe.stage_export(source, target, checksums)
    assert not target.exists()
    (source / 'ladunki.jsonl.gz').write_text('ladunki.jsonl.gz')
    assert probe.stage_export(source, target, checksums) == checksums
    assert probe.stage_export(source, target, checksums) == checksums


def test_existing_different_export_and_bad_zip_are_rejected(tmp_path):
    source, target = tmp_path / 'upload', tmp_path / 'import'
    source.mkdir(); target.mkdir()
    (source / 'manifest.json').write_text('correct')
    (target / 'manifest.json').write_text('keep')
    with pytest.raises(RuntimeError, match='nie nadpisano'):
        probe.stage_export(source, target, {'manifest.json': probe.file_sha256(source / 'manifest.json')})
    assert (target / 'manifest.json').read_text() == 'keep'
    bad = tmp_path / 'bad.zip'
    bad.write_bytes(b'partial upload')
    with pytest.raises(RuntimeError, match='suma ZIP'):
        probe.verified_bundle(bad, probe.BUNDLE_SHA256)


def test_packaging_after_setup_failure_and_secret_exclusion(tmp_path):
    root = tmp_path / 'proba-c-vscode'
    root.mkdir()
    (root / '.env').write_text('DO_NOT_EXPORT')
    (tmp_path / 'bielik.log').write_text('failed loading GPU')
    output = tmp_path / 'logs.zip'
    report = probe.package_logs(tmp_path, root, output)
    assert len(report['missing_top_level_logs']) == 3
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {'bielik.log', 'logs_manifest.json'}
    with pytest.raises(FileExistsError):
        probe.package_logs(tmp_path, root, output)
