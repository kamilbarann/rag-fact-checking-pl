"""Exercise real Git tags only in temporary, isolated repositories."""

import fcntl
import hashlib
import json
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from src.experiments import freeze as module
from src.experiments.freeze import verify_freeze


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Synthetic test")
    git(root, "config", "user.email", "test@example.invalid")
    (root / ".gitignore").write_text("data/\n")
    (root / "config/nested").mkdir(parents=True)
    (root / "prompts").mkdir()
    (root / "config/model.yaml").write_text("model: test-encoder\n")
    (root / "config/nested/extra.yaml").write_text("value: 17\n")
    (root / "prompts/verdict.md").write_text("Uzasadnij werdykt.\n")
    # The evidence file is an uncommitted build artifact, like the collection,
    # so the freeze pins it by checksum rather than through `files`.
    evidence = root / "data/evidence/dowody-test.jsonl"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in [
        {"record_type": "evidence_run", "schema_version": 1, "id_dowodow": "dowody-test",
         "claims_sha256": "b" * 64, "pula_kandydatow": 20, "do_promptu": 5,
         "max_fragmentow_z_dokumentu": 2, "kolekcja": "korpus", "na_serwerze": True,
         "hnsw_ef": 128},
        {"record_type": "evidence", "id_twierdzenia": "c-1", "twierdzenie": "Twierdzenie.",
         "zapytanie_sha256": "c" * 64, "kandydaci": [], "wybrane": {"gesty": [], "gesty_reranking": []},
         "czasy_ms": {"kodowanie": 1.0, "wyszukiwanie": 2.0, "reranking": 3.0}},
    ]), encoding="utf-8")
    settings = {
        "tag": "test-freeze-v1", "output_directory": "data/runs/frozen",
        "collection": {"tryb": "lokalny", "name": "korpus", "path": "data/index/qdrant"},
        "dowody": {"plik": "data/evidence/dowody-test.jsonl"},
        "models": {"embedding": {"config": "config/model.yaml", "name_key": "model",
                                  "version_kind": "hf_commit", "revision": "a" * 40}},
    }
    config_path = root / "config/zamrozenie.yaml"
    config_path.write_text(yaml.safe_dump(settings))
    directory = root / "data/index/qdrant"
    (directory / "collection/korpus").mkdir(parents=True)
    (directory / ".lock").write_text("existing Qdrant lock")
    database = directory / "collection/korpus/storage.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE points (id TEXT PRIMARY KEY, point BLOB)")
        connection.executemany("INSERT INTO points VALUES (?, ?)", [(str(i), b"payload") for i in range(3)])
    git(root, "add", ".")
    git(root, "commit", "-qm", "synthetic frozen inputs")
    return root, config_path, settings, database


def test_freeze_creates_tag_citable_bundle_and_exact_readonly_count(repository):
    root, path, _, database = repository
    before = database.read_bytes()
    commit = git(root, "rev-parse", "HEAD")
    report = module.freeze(root, path)
    frozen_path = report.with_suffix(".json")
    frozen = json.loads(frozen_path.read_text())
    assert frozen["commit"] == commit
    assert git(root, "rev-parse", "test-freeze-v1^{commit}") == commit
    assert git(root, "cat-file", "-t", "refs/tags/test-freeze-v1") == "tag"
    assert len(frozen["commit_short"]) == 12
    assert datetime.fromisoformat(frozen["frozen_at_utc"]).utcoffset().total_seconds() == 0
    assert datetime.fromisoformat(frozen["frozen_at_local"]).tzinfo is not None
    assert frozen["collection"]["points_count"] == 3
    assert database.read_bytes() == before
    assert git(root, "status", "--porcelain") == ""
    assert set(frozen["files"]) == {"config/zamrozenie.yaml", "config/model.yaml",
                                     "config/nested/extra.yaml", "prompts/verdict.md"}
    for name, entry in frozen["files"].items():
        assert entry["sha256"] == hashlib.sha256((root / name).read_bytes()).hexdigest()
    checksum = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    assert frozen_path.with_suffix(".sha256").read_text().split()[0] == checksum
    assert checksum in git(root, "for-each-ref", "--format=%(contents)", "refs/tags/test-freeze-v1")
    assert "3 punktów" in report.read_text()
    assert "test-encoder" in report.read_text()
    assert verify_freeze(root, frozen_path) == frozen


@pytest.mark.parametrize("kind", ["tracked", "untracked", "ignored_config"])
def test_freeze_rejects_uncommitted_inputs(repository, kind):
    root, path, _, _ = repository
    if kind == "tracked":
        (root / "prompts/verdict.md").write_text("changed")
    elif kind == "untracked":
        (root / "new.py").write_text("# unfinished")
    else:
        (root / ".git/info/exclude").write_text("config/ignored.yaml\n")
        (root / "config/ignored.yaml").write_text("hidden: true")
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        module.freeze(root, path)
    assert git(root, "tag", "--list") == ""


def test_freeze_never_overwrites_tag_or_report(repository):
    root, path, settings, _ = repository
    report = module.freeze(root, path)
    with pytest.raises(ValueError, match="already exists"):
        module.freeze(root, path)
    settings["output_directory"] = "data/runs/another-output"
    path.write_text(yaml.safe_dump(settings))
    git(root, "add", str(path))
    git(root, "commit", "-qm", "new output, same frozen tag")
    with pytest.raises(ValueError, match="tag already exists"):
        module.freeze(root, path)
    assert report.exists()


def test_active_qdrant_blocks_freeze_without_modifying_collection(repository):
    root, path, _, database = repository
    before = database.read_bytes()
    with (root / "data/index/qdrant/.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="Qdrant is in use"):
            module.freeze(root, path)
    assert database.read_bytes() == before
    assert git(root, "tag", "--list") == ""


@pytest.mark.parametrize("revision", [None, "main", "latest", "abc123"])
def test_missing_or_mutable_local_model_revision_blocks_tag(repository, revision):
    root, path, settings, _ = repository
    settings["models"]["embedding"]["revision"] = revision
    path.write_text(yaml.safe_dump(settings))
    git(root, "add", str(path))
    git(root, "commit", "-qm", "invalid version")
    with pytest.raises(ValueError):
        module.freeze(root, path)
    assert git(root, "tag", "--list") == ""


def test_concurrent_change_aborts_before_tag(repository, monkeypatch):
    root, path, _, _ = repository
    original = module.model_manifest

    def drift(*args):
        result = original(*args)
        (root / "prompts/verdict.md").write_text("concurrent edit")
        return result

    monkeypatch.setattr(module, "model_manifest", drift)
    with pytest.raises(ValueError, match="changed during freeze"):
        module.freeze(root, path)
    assert git(root, "tag", "--list") == ""
    assert not (root / "data/runs/frozen").exists()


def test_tampering_cannot_be_hidden_by_recomputing_manifest_checksum(repository):
    root, path, _, _ = repository
    frozen_path = module.freeze(root, path).with_suffix(".json")
    data = json.loads(frozen_path.read_text())
    data["collection"]["points_count"] = 999
    frozen_path.write_text(json.dumps(data))
    frozen_path.with_suffix(".sha256").write_text(module.sha256(frozen_path))
    with pytest.raises(ValueError, match="annotated tag"):
        verify_freeze(root, frozen_path)


def test_tag_failure_does_not_publish_bundle(repository, monkeypatch):
    root, path, _, _ = repository
    run = subprocess.run

    def reject_tag(args, **kwargs):
        if "tag" in args and "-a" in args:
            raise subprocess.CalledProcessError(1, args)
        return run(args, **kwargs)

    monkeypatch.setattr(module.subprocess, "run", reject_tag)
    with pytest.raises(subprocess.CalledProcessError):
        module.freeze(root, path)
    assert not (root / "data/runs/frozen").exists()
    assert not list((root / "data/runs").glob(".freeze-*"))


def test_omitting_a_configured_judge_blocks_freeze(repository):
    root, path, _, _ = repository
    (root / "config/ewaluacja.yaml").write_text("sedzia:\n  nazwa: test-judge-v1\n")
    git(root, "add", "config/ewaluacja.yaml")
    git(root, "commit", "-qm", "add judge without recording its version")
    with pytest.raises(ValueError, match="Missing model versions"):
        module.freeze(root, path)
    assert git(root, "tag", "--list") == ""


def test_untracked_code_invalidates_frozen_run(repository):
    root, path, _, _ = repository
    frozen_path = module.freeze(root, path).with_suffix(".json")
    (root / "new_code.py").write_text("# code outside the frozen commit")
    with pytest.raises(ValueError, match="clean frozen commit"):
        verify_freeze(root, frozen_path)


def test_server_manifest_records_mode_hnsw_count_and_closes_client(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    instances = []

    class Client:
        closed = False

        def __init__(self, **kwargs):
            assert kwargs == {"url": "http://127.0.0.1:6333", "trust_env": False}
            instances.append(self)

        def get_collection(self, name):
            assert name == "korpus"
            return SimpleNamespace(status="green", config=SimpleNamespace(hnsw_config=SimpleNamespace(
                model_dump=lambda: {"m": 16, "ef_construct": 100, "optional": None})))

        def count(self, name, *, exact):
            assert name == "korpus" and exact
            return SimpleNamespace(count=123)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "qdrant_client", SimpleNamespace(QdrantClient=Client))
    settings = {"tryb": "serwer", "url": "http://127.0.0.1:6333", "name": "korpus"}
    with module.collection_manifest(tmp_path, settings) as manifest:
        assert manifest["tryb"] == "serwer"
        assert manifest["points_count"] == 123
        assert manifest["hnsw"] == {"m": 16, "ef_construct": 100}
    assert instances[0].closed


def test_collection_mode_is_never_inferred(tmp_path):
    with pytest.raises(ValueError, match="collection.tryb"):
        with module.collection_manifest(tmp_path, {"name": "korpus", "path": "data/index/qdrant"}):
            pytest.fail("The mode must be explicit before reading the collection")
