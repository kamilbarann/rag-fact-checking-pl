"""One durable JSONL object per (run, claim), including resumed attempts.

New claims append. Checkpoints/resumptions atomically replace their one row,
retaining previous attempts inside it. A stable sidecar lock survives rename.
"""

from __future__ import annotations

import copy
import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class RunJournal:
    def __init__(self, path: str | Path, header: dict[str, Any]) -> None:
        self.path, self.header = Path(path), copy.deepcopy(header)
        self.rows: list[dict[str, Any]] = []
        self.positions: dict[tuple[str, str], int] = {}
        self.locked = False

    @contextmanager
    def transaction(self) -> Iterator[RunJournal]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.locked = True
            try:
                self._load()
                yield self
            finally:
                self.locked = False
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _load(self) -> None:
        raw = self.path.read_bytes() if self.path.exists() else b""
        lines = raw.splitlines(keepends=True)
        self.rows, self.positions = [], {}
        damaged_tail = False
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Row must be an object")
            except (ValueError, UnicodeDecodeError):
                if index != len(lines) - 1 or index == 0:
                    raise ValueError("Corrupt run journal") from None
                damaged_tail = True
                break
            self.rows.append(row)
        if not self.rows:
            self.rows = [{**self.header, "started_at": datetime.now(timezone.utc).isoformat()}]
            self._replace(self.rows)
        if {k: v for k, v in self.rows[0].items() if k != "started_at"} != self.header:
            raise ValueError("Run configuration, corpus, code or prompts changed; start a new journal")
        for index, row in enumerate(self.rows[1:], 1):
            key = (row.get("id_przebiegu"), row.get("id_twierdzenia"))
            if key[0] != self.header["id_przebiegu"] or not isinstance(key[1], str) or not key[1]:
                raise ValueError("Invalid run/claim key in journal")
            if key in self.positions:
                raise ValueError("Duplicate run/claim object in journal")
            self.positions[key] = index
        if damaged_tail or (raw and not raw.endswith(b"\n")):
            self._replace(self.rows)

    def get(self, run_id: str, claim_id: str) -> dict[str, Any] | None:
        if not self.locked:
            raise RuntimeError("Journal access requires a transaction")
        position = self.positions.get((run_id, claim_id))
        return copy.deepcopy(self.rows[position]) if position is not None else None

    def save(self, row: dict[str, Any]) -> None:
        if not self.locked:
            raise RuntimeError("Journal writes require a transaction")
        # Roundtrip before mutation: serialization failures must preserve the old record.
        encoded = self._encode(row)
        frozen = json.loads(encoded)
        key = (row["id_przebiegu"], row["id_twierdzenia"])
        if key[0] != self.header["id_przebiegu"]:
            raise ValueError("Wrong run id")
        position = self.positions.get(key)
        if position is None:
            with self.path.open("ab") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            self.positions[key] = len(self.rows)
            self.rows.append(frozen)
        else:
            updated = self.rows.copy()
            updated[position] = frozen
            self._replace(updated)
            self.rows = updated

    @staticmethod
    def _encode(row: dict[str, Any]) -> bytes:
        return (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

    def _replace(self, rows: list[dict[str, Any]]) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            with temporary.open("wb") as handle:
                for row in rows:
                    handle.write(self._encode(row))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
