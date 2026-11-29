"""Append-only JSONL log, one file per opencode session, with an optional record sink (tracing)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class SessionLog:
    def __init__(self, path: Path, sink: Callable[[dict], None] | None = None) -> None:
        self.path = Path(path)
        self.sink = sink

    def write(self, kind: str, **fields: Any) -> dict:
        record = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **fields}
        self._append(record)
        if self.sink is not None:
            try:
                self.sink(record)
            except Exception as e:  # tracing must never break a run
                self._append({"ts": datetime.now(timezone.utc).isoformat(), "kind": "tracer.error",
                              "record_kind": kind, "error": repr(e)})
        return record

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
