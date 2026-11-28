"""File-based injection queue shared with the opencode plugin (plugin/inject.ts).

Layout: <root>/<sessionID>/<ns>_<item_id>.json
- writers create `<name>.tmp`, then rename to `<name>.json` (atomic)
- a consumer claims an item by renaming `.json` -> `.claimed`; only one wins
- the claimant deletes the `.claimed` file after use
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MARKER_HEADER = "[External update received while you were working | id={id}]"
_MARKER_RE = re.compile(r"\[External update received while you were working \| id=(inj_[0-9a-f]{12})\]")


@dataclass
class InjectItem:
    id: str
    text: str
    wake: bool
    queued_at: str


def format_marker(item: InjectItem) -> str:
    return "\n\n" + MARKER_HEADER.format(id=item.id) + "\n" + item.text


def find_marker_ids(text: str) -> list[str]:
    return _MARKER_RE.findall(text or "")


class InjectQueue:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _dir(self, session_id: str) -> Path:
        return self.root / session_id

    def enqueue(self, session_id: str, text: str, wake: bool = False) -> InjectItem:
        if not text or not text.strip():
            raise ValueError("injected text must not be empty")
        item = InjectItem(
            id="inj_" + secrets.token_hex(6),
            text=text,
            wake=wake,
            queued_at=datetime.now(timezone.utc).isoformat(),
        )
        d = self._dir(session_id)
        d.mkdir(parents=True, exist_ok=True)
        name = f"{time.time_ns():020d}_{item.id}"
        tmp = d / f"{name}.tmp"
        tmp.write_text(json.dumps(item.__dict__, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, d / f"{name}.json")
        return item

    def claim_all(self, session_id: str, *, keep: bool = False) -> list[InjectItem]:
        """Claim every queued item, in queue order.

        keep=False deletes the claimed files immediately. keep=True leaves them as `.claimed`
        until the caller confirms delivery with ack() or puts them back with release().
        """
        d = self._dir(session_id)
        if not d.is_dir():
            return []
        items: list[InjectItem] = []
        for path in sorted(d.glob("*.json")):
            claimed = path.with_suffix(".claimed")
            try:
                os.rename(path, claimed)
            except FileNotFoundError:
                continue  # another consumer won this item
            try:
                items.append(InjectItem(**json.loads(claimed.read_text(encoding="utf-8"))))
            finally:
                if not keep:
                    claimed.unlink(missing_ok=True)
        return items

    def _claimed_path(self, session_id: str, item: InjectItem) -> Path | None:
        return next(self._dir(session_id).glob(f"*_{item.id}.claimed"), None)

    def ack(self, session_id: str, items: list[InjectItem]) -> None:
        for item in items:
            if (p := self._claimed_path(session_id, item)) is not None:
                p.unlink(missing_ok=True)

    def release(self, session_id: str, items: list[InjectItem]) -> None:
        for item in items:
            if (p := self._claimed_path(session_id, item)) is not None:
                os.replace(p, p.with_suffix(".json"))

    def pending(self, session_id: str) -> int:
        d = self._dir(session_id)
        return len(list(d.glob("*.json"))) if d.is_dir() else 0
