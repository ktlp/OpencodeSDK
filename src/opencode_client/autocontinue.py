"""Auto-continue: some models stop before the work is done; nudge them until a condition holds."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

if TYPE_CHECKING:
    from .session import Session

Condition = Callable[["Session"], "bool | Awaitable[bool]"]


@dataclass
class AutoContinue:
    """When a run (and its background work) finishes and `condition(session)` is False,
    send `message` and keep waiting, at most `max_attempts` times per user prompt."""

    condition: Condition
    message: str = "Continue. The task is not finished yet."
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")


class FileExists:
    """Condition: a file exists (relative paths resolve against the server's directory)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __call__(self, session: "Session") -> bool:
        if self.path.is_absolute():
            return self.path.exists()
        return ((session.server.directory or Path.cwd()) / self.path).exists()

    def __repr__(self) -> str:
        return f"FileExists({str(self.path)!r})"
