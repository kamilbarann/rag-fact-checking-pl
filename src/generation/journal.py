"""Append-only generation journal; interrupted transport remains resumable."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


class GenerationJournal:
    def __init__(self, path: str | Path, header: dict[str, Any]) -> None:
        self.path, self.header = Path(path), header

    def record(self, claim_id: str, input_hash: str,
               produce: Callable[[dict[str, Any] | None], dict[str, Any]]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as handle:
            # Two processes must not charge for the same claim concurrently.
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            lines = handle.readlines()
            rows, valid_end = [], 0
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Journal row must be an object")
                except (ValueError, UnicodeDecodeError):
                    if index != len(lines) - 1:
                        raise ValueError("Corrupt journal row before EOF") from None
                    handle.truncate(valid_end)
                    break
                rows.append(row)
                valid_end += len(line)
            if rows and {k: v for k, v in rows[0].items() if k != "started_at"} != self.header:
                raise ValueError("Journal configuration/code/prompts changed; use a new run_id and journal")
            if rows and not lines[len(rows) - 1].endswith(b"\n"):
                handle.write(b"\n")
            if not rows:
                self._append(handle, {**self.header, "started_at": datetime.now(timezone.utc).isoformat()})
            previous = None
            for row in rows[1:]:
                if row.get("id_twierdzenia") == claim_id:
                    previous = row
            if previous:
                if previous.get("input_sha256") != input_hash:
                    raise ValueError("Claim/evidence changed under the same claim id")
                if previous.get("status") in {"ok", "structural_error"}:
                    return previous
            result = produce(previous)
            self._append(handle, result)
            return result

    @staticmethod
    def _append(handle: Any, row: dict[str, Any]) -> None:
        handle.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
