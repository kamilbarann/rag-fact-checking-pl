"""Create an annotated Git tag and a citable, checksummed freeze bundle.

    uv run python -m src.experiments.freeze --config config/zamrozenie.yaml

No commit, index mutation, dataset evaluation, tag replacement or push occurs.
The explicit Qdrant mode selects read-only server queries or locked SQLite.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

import yaml

from src.pipeline.dowody import EvidenceFile


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def repo_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Freeze paths must stay inside the repository")
    return path


def file_manifest(root: Path, commit: str) -> dict[str, dict[str, Any]]:
    result = {}
    for directory in ("config", "prompts"):
        paths = sorted((root / directory).rglob("*"))
        if not paths:
            raise ValueError(f"Missing or empty {directory}/")
        for path in paths:
            if path.is_symlink():
                raise ValueError(f"Symlinks are not supported in a freeze: {path}")
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            # This also rejects ignored/untracked files and skip-worktree drift.
            committed = subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{relative}"])
            raw = path.read_bytes()
            if raw != committed:
                raise ValueError(f"Uncommitted configuration or prompt: {relative}")
            result[relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return result


def _lookup(data: Any, key: str) -> Any:
    for part in key.split("."):
        data = data[part]
    return data


def model_manifest(root: Path, declarations: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(declarations, dict) or not declarations:
        raise ValueError("Explicit model names and versions are required")
    result = {}
    references = set()
    for role, declaration in declarations.items():
        allowed = {"config", "name_key", "version_kind", "revision", "revision_key"}
        if (not isinstance(declaration, dict) or set(declaration) - allowed
                or not {"config", "name_key", "version_kind"} <= set(declaration)
                or ("revision" in declaration) == ("revision_key" in declaration)):
            raise ValueError(f"Invalid model declaration: {role}")
        path = repo_path(root, declaration["config"])
        if not path.is_relative_to(root / "config"):
            raise ValueError("Model declarations must refer to config/ files")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        references.add((declaration["config"], declaration["name_key"]))
        name = _lookup(data, declaration["name_key"])
        revision = (_lookup(data, declaration["revision_key"]) if "revision_key" in declaration
                    else declaration["revision"])
        if not isinstance(name, str) or not name.strip() or not isinstance(revision, str) or not revision.strip():
            raise ValueError(f"Missing model name or immutable version: {role}")
        kind = declaration["version_kind"]
        if kind not in {"hf_commit", "sha256", "provider_model_id"}:
            raise ValueError(f"Unknown model version kind: {role}")
        length = {"hf_commit": 40, "sha256": 64}.get(kind)
        if length and not re.fullmatch(rf"[0-9a-f]{{{length}}}", revision):
            raise ValueError(f"{role} requires a {length}-digit immutable hexadecimal revision")
        if kind == "provider_model_id" and revision != name:
            raise ValueError("Provider version must be the exact configured model identifier")
        result[role] = {"name": name, "version": revision, "version_kind": kind,
                        "source_config": declaration["config"], "name_key": declaration["name_key"]}
        if declaration["name_key"] == "models.bielik.model":
            deployment = data["models"]["bielik"]["deployment"]
            if not deployment.get("server_version") or deployment.get("quantization_bits") != 4:
                raise ValueError("Bielik needs a server version and a four-bit deployment")
            result[role]["deployment"] = deployment
    expected = set()
    for name, key in (("fragmenty", "tokenizator"), ("wyszukiwanie", "reranking.model"),
                      ("ewaluacja", "sedzia.nazwa")):
        path = root / f"config/{name}.yaml"
        if path.exists():
            expected.add((f"config/{name}.yaml", key))
    generation_path = root / "config/generation.yaml"
    if generation_path.exists():
        generation = yaml.safe_load(generation_path.read_text(encoding="utf-8"))
        expected.update(("config/generation.yaml", f"models.{role}.model") for role in generation["models"])
    if expected - references:
        raise ValueError(f"Missing model versions for configured components: {sorted(expected - references)}")
    return result


# How the collection was served while the run used it. Recorded because the two
# are different search engines, not two deployments of one: the local client
# answers every query by exact brute force over the whole collection and ignores
# `SearchParams` entirely, so it never builds the HNSW index that section 3.4 of
# the thesis describes. A manifest that does not say which one stood behind the
# run cannot tell an approximate-search result from an exhaustive one.
MODES = ("lokalny", "serwer")


def evidence_manifest(root: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Pin the evidence file the way the corpus is pinned: by checksum.

    Every RAG configuration of table 2.3 reads its fragments from this one file
    instead of querying the index, so that the four configurations are compared
    on identical material. That guarantee is only worth what its checksum is: a
    rebuilt evidence file is a different experiment even when the claims and the
    corpus are unchanged, because approximate search can return a different pool
    for the same query. Recorded here rather than in `files` because the file is
    a build artifact and is not committed, exactly like the collection.
    """
    if set(settings) != {"plik"}:
        raise ValueError("Evidence freeze settings take exactly plik")
    path = repo_path(root, settings["plik"])
    if not path.is_file():
        raise ValueError(f"Evidence file is missing: {settings['plik']}")
    evidence = EvidenceFile(path)
    if not len(evidence):
        raise ValueError("Cannot freeze an empty evidence file")
    header = evidence.header or {}
    if not header.get("na_serwerze"):
        raise ValueError("Frozen evidence must have been built against a Qdrant server")
    return {"plik": path.relative_to(root).as_posix(),
            "sha256": sha256(path), "bytes": path.stat().st_size,
            "twierdzen": len(evidence), "id_dowodow": header.get("id_dowodow"),
            "claims_sha256": header.get("claims_sha256"),
            "pula_kandydatow": header.get("pula_kandydatow"),
            "do_promptu": header.get("do_promptu"),
            "max_fragmentow_z_dokumentu": header.get("max_fragmentow_z_dokumentu"),
            "hnsw_ef": header.get("hnsw_ef"), "kolekcja": header.get("kolekcja")}


@contextmanager
def collection_manifest(root: Path, settings: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Dispatches on the declared mode. The mode is required, never inferred.

    An implicit default is how the confusion arose in the first place: the
    approximation check of point 11 ran against a local client, compared exact
    search with exact search, and returned perfect agreement as a tautology.
    """
    mode = settings.get("tryb")
    if mode not in MODES:
        raise ValueError(f"collection.tryb must be one of {list(MODES)}, not {mode!r}")
    rest = {k: v for k, v in settings.items() if k != "tryb"}
    if mode == "serwer":
        yield server_collection(rest)
        return
    with locked_collection(root, rest) as manifest:
        yield manifest


def server_collection(settings: dict[str, Any]) -> dict[str, Any]:
    """A collection held by a running Qdrant server, with its index parameters.

    The HNSW settings are part of the manifest because they are part of what the
    search does. Two runs against the same vectors with different `m` or
    `ef_construct` are not the same configuration.
    """
    from qdrant_client import QdrantClient

    if set(settings) != {"url", "name"} or not re.fullmatch(r"[\w-]+", settings["name"]):
        raise ValueError("Invalid server collection settings")
    url = urlsplit(settings["url"])
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
            or url.query or url.fragment):
        raise ValueError("Collection URL must be HTTP(S), without embedded credentials")
    client = QdrantClient(url=settings["url"], trust_env=False)
    try:
        info = client.get_collection(settings["name"])
        count = client.count(settings["name"], exact=True).count
        if count <= 0:
            raise ValueError("Cannot freeze an empty collection")
        hnsw = getattr(info.config.hnsw_config, "model_dump", lambda: {})()
        if not hnsw:
            raise ValueError("Server did not provide HNSW configuration")
        return {
            **settings, "tryb": "serwer", "points_count": count, "exact": True,
            "count_method": "Qdrant count(exact=True) over HTTP",
            "hnsw": {k: v for k, v in hnsw.items() if v is not None},
            "status": str(getattr(info, "status", "")),
        }
    finally:
        client.close()


@contextmanager
def locked_collection(root: Path, settings: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The supported local persistence schema physically deletes removed points."""
    if set(settings) != {"path", "name"} or not re.fullmatch(r"[\w-]+", settings["name"]):
        raise ValueError("Invalid local collection settings")
    directory = repo_path(root, settings["path"])
    database = directory / "collection" / settings["name"] / "storage.sqlite"
    # Never create the lock or database: this command cannot create a collection.
    with (directory / ".lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Qdrant is in use; close its local client before freezing") from None
        try:
            connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
            try:
                connection.execute("PRAGMA query_only=ON")
                columns = connection.execute("PRAGMA table_info(points)").fetchall()
                if [column[1:3] for column in columns] != [("id", "TEXT"), ("point", "BLOB")]:
                    raise ValueError("Unsupported Qdrant persistence schema")
                connection.execute("BEGIN")
                count = connection.execute("SELECT COUNT(*) FROM points").fetchone()[0]
                if count <= 0:
                    raise ValueError("Cannot freeze an empty collection")
                yield {**settings, "tryb": "lokalny", "points_count": count,
                       "exact": True,
                       "count_method": "read-only SQLite COUNT(*) under Qdrant lock",
                       "schema": "points(id TEXT PRIMARY KEY, point BLOB)",
                       # Stated in the manifest, not left to be inferred later.
                       "hnsw": None,
                       "uwaga": "tryb lokalny nie buduje indeksu HNSW i odpowiada "
                                "pelnym przegladem; nie nadaje sie do przebiegu "
                                "testowego opisanego w sekcji 3.4"}
            finally:
                connection.close()
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def render_manifest(manifest: dict[str, Any], checksum: str) -> str:
    rows = ["# Zamrożenie konfiguracji", "", f"Tag Git: `{manifest['tag']}`.  ",
            f"Commit: `{manifest['commit']}` (`{manifest['commit_short']}`).  ",
            f"Data UTC: {manifest['frozen_at_utc']}.  ",
            f"Data lokalna: {manifest['frozen_at_local']}.  ",
            f"SHA-256 manifestu JSON: `{checksum}`.", "",
            f"Kolekcja `{manifest['collection']['name']}`: **{manifest['collection']['points_count']} punktów**, "
            f"tryb **{manifest['collection']['tryb']}**"
            + ("" if manifest["collection"].get("hnsw") is not None
               else " (bez indeksu HNSW, odpowiedzi pełnym przeglądem)"),
            "(dokładne zliczenie kolekcji, bez filtrów).", "",
            f"Dowody `{manifest['dowody']['plik']}`: **{manifest['dowody']['twierdzen']} twierdzeń**, "
            f"pula {manifest['dowody']['pula_kandydatow']}, do promptu {manifest['dowody']['do_promptu']}.  ",
            f"SHA-256 dowodów: `{manifest['dowody']['sha256']}` ({manifest['dowody']['bytes']} bajtów).  ",
            "Wszystkie konfiguracje RAG czytają fragmenty z tego pliku i nie odpytują indeksu.", "",
            "| Rola | Model | Wersja | Rodzaj wersji |", "|---|---|---|---|"]
    for role, model in manifest["models"].items():
        rows.append(f"| {role} | {model['name']} | `{model['version']}` | {model['version_kind']} |")
    rows += ["", "Identyfikator API dokumentuje wywołaną wersję dostawcy; nie jest sumą jego wag.",
             "", "| Plik | SHA-256 | Bajty |", "|---|---|---:|"]
    for path, entry in manifest["files"].items():
        rows.append(f"| `{path}` | `{entry['sha256']}` | {entry['bytes']} |")
    return "\n".join(rows) + "\n"


def freeze(root: Path, config_path: Path) -> Path:
    root = root.resolve()
    config_path = repo_path(root, str(config_path))
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or set(settings) != {"tag", "output_directory", "collection",
                                                           "models", "dowody"}:
        raise ValueError("Unknown or missing freeze settings")
    tag = settings["tag"]
    if not isinstance(tag, str) or not tag or tag.startswith("-"):
        raise ValueError("Freeze tag must be a nonempty Git tag name")
    git(root, "check-ref-format", f"refs/tags/{tag}")
    output = repo_path(root, settings["output_directory"])
    if output.exists():
        raise ValueError("Freeze output already exists; never overwrite a frozen bundle")
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit all working-tree changes before freezing")
    # Artifacts must not make the commit dirty while the snapshot is assembled.
    if subprocess.run(["git", "-C", str(root), "check-ignore", "-q", str(output)], check=False).returncode:
        raise ValueError("The freeze output must be in an ignored artifact directory")
    if subprocess.run(["git", "-C", str(root), "show-ref", "--verify", "--quiet", f"refs/tags/{tag}"],
                      check=False).returncode == 0:
        raise ValueError("Freeze tag already exists; tags are never moved")
    commit = git(root, "rev-parse", "HEAD")
    files = file_manifest(root, commit)
    if config_path.relative_to(root).as_posix() not in files:
        raise ValueError("Freeze configuration must be versioned under config/")
    models = model_manifest(root, settings["models"])
    dowody = evidence_manifest(root, settings["dowody"])
    with collection_manifest(root, settings["collection"]) as collection:
        timestamp = datetime.now(timezone.utc)
        manifest = {"schema_version": 1, "tag": tag, "commit": commit,
                    "commit_short": git(root, "rev-parse", "--short=12", commit),
                    "frozen_at_utc": timestamp.isoformat(),
                    "frozen_at_local": timestamp.astimezone().isoformat(),
                    "files": files, "models": models, "collection": collection,
                    "dowody": dowody}
        raw = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        checksum = hashlib.sha256(raw).hexdigest()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".freeze-", dir=output.parent))
        tagged = False
        try:
            for name, content in {"manifest.json": raw,
                                  "manifest.md": render_manifest(manifest, checksum).encode(),
                                  "manifest.sha256": f"{checksum}  manifest.json\n".encode()}.items():
                with (temporary / name).open("wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
            if (git(root, "rev-parse", "HEAD") != commit or git(root, "status", "--porcelain", "--untracked-files=all")
                    or file_manifest(root, commit) != files):
                raise ValueError("Repository changed during freeze; no tag created")
            # The complete JSON is in the annotated tag too, permitting recovery
            # if the process dies between tag creation and the directory rename.
            annotation = f"Configuration freeze; manifest SHA-256: {checksum}\n\n".encode() + raw
            subprocess.run(["git", "-C", str(root), "-c", "tag.gpgSign=false", "tag", "-a", tag,
                            commit, "-F", "-"], input=annotation, check=True)
            tagged = True
            os.rename(temporary, output)
            descriptor = os.open(output.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if not tagged:
                shutil.rmtree(temporary, ignore_errors=True)
    return output / "manifest.md"


def verify_freeze(root: Path, path: Path) -> dict[str, Any]:
    """Read-only guard for run entry points; never changes evaluation settings."""
    frozen = json.loads(path.read_text(encoding="utf-8"))
    checksum = path.with_suffix(".sha256").read_text().split()[0]
    if sha256(path) != checksum:
        raise ValueError("Freeze manifest checksum mismatch")
    if git(root, "rev-parse", f"refs/tags/{frozen['tag']}^{{commit}}") != frozen["commit"]:
        raise ValueError("Freeze tag does not identify its recorded commit")
    annotation = git(root, "for-each-ref", "--format=%(contents)", f"refs/tags/{frozen['tag']}")
    if annotation != (f"Configuration freeze; manifest SHA-256: {checksum}\n\n"
                      + path.read_text(encoding="utf-8")).strip():
        raise ValueError("Freeze manifest differs from the annotated tag")
    if git(root, "rev-parse", "HEAD") != frozen["commit"] or git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("A run must use the clean frozen commit and configuration")
    if file_manifest(root, frozen["commit"]) != frozen["files"]:
        raise ValueError("Configuration or prompt checksums differ from the freeze")
    # The evidence is not in `files`: it is an uncommitted build artifact, so its
    # checksum is verified here explicitly. A rebuilt pool is a different
    # experiment even with an identical corpus and identical claims.
    dowody = repo_path(root, frozen["dowody"]["plik"])
    if not dowody.is_file() or sha256(dowody) != frozen["dowody"]["sha256"]:
        raise ValueError("Evidence file is missing or differs from the freeze")
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/zamrozenie.yaml"))
    args = parser.parse_args()
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    print(freeze(root, args.config))


if __name__ == "__main__":
    main()
