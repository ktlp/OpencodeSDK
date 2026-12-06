"""Keep an agent working when model calls fail.

OpenCode already retries transient provider errors itself (5xx, 429, dropped connections,
timeouts), with backoff, for about a minute and a half. A `Resilience` policy handles what is left:

- a run that still fails is continued: after a backoff, on the same model, then on the next
  model of `fallback_models`; errors a retry cannot fix (auth, region, unknown model, malformed
  output, exhausted quota) switch model at once; with `forever=True` the chain starts over,
  so the agent never gives up;
- a model call that goes silent for `stall_timeout` seconds is interrupted and continued;
- a subagent whose run fails is revived on the fallback models, and its parent is told so;
- if `opencode serve` exits, the server restarts it (`OpencodeServer.start(restart=True)`, the
  default) and the interrupted run is continued.

    session = await server.session(resilience=Resilience(
        fallback_models=["opencode-go/minimax-m4#medium", "openai/gpt-6.2-sol#high"]))
    turn = await session.prompt("...")   # returns when the work is done, whatever failed meanwhile

Every failure and recovery is logged (`recover` records) and passed to `on_failure`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .model import ModelRef

# Errors that the same model will not get past by retrying.
_SWITCH_TYPES = {"provider.auth", "provider.invalid-output", "provider.free-limit", "provider.quota",
                 "provider.not-found", "provider.forbidden"}
_SWITCH_STATUS = {400, 401, 402, 403, 404}
_SWITCH_WORDS = ("hosted outside", "region", "not found", "quota", "insufficient", "billing", "invalid api key",
                 "unauthorized", "forbidden", "not supported")
_CONTEXT_WORDS = ("context length", "context window", "too many tokens", "prompt is too long", "maximum context")


def classify(error: dict | None) -> str:
    """`switch` (try another model), `compact` (the conversation is too long), or `retry`."""
    error = error or {}
    etype = str(error.get("type") or "")
    message = str(error.get("message") or "").lower()
    if "context" in etype or any(w in message for w in _CONTEXT_WORDS):
        return "compact"
    if etype in _SWITCH_TYPES or error.get("status") in _SWITCH_STATUS or any(w in message for w in _SWITCH_WORDS):
        return "switch"
    return "retry"


@dataclass
class Resilience:
    fallback_models: list[str] = field(default_factory=list)  # tried in order after the session's own model
    attempts: int = 2  # tries per model (after OpenCode's own retries) before moving to the next one
    backoff: float = 5.0  # seconds before a retry; doubles with every failure in a row
    max_backoff: float = 300.0
    forever: bool = True  # after the last model, start over (False: raise RunError when all failed)
    stall_timeout: float | None = 600.0  # a model call silent this long is interrupted and continued
    subagents: bool = True  # revive subagents whose run failed
    message: str = ("Your previous attempt was cut short by an error ({error}). Continue the task from where "
                    "you left off; do not redo finished work.")
    on_failure: Callable[[dict], Awaitable[None] | None] | None = None  # called with each `recover` record

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be at least 1")
        self.fallback_models = [str(ModelRef.parse(m)) for m in self.fallback_models]

    def delay(self, failures_in_a_row: int) -> float:
        return min(self.max_backoff, self.backoff * 2 ** max(0, failures_in_a_row - 1))


class Chain:
    """Which model to use next, for one run (or one subagent)."""

    def __init__(self, policy: Resilience, current: str | None) -> None:
        self.policy = policy
        self.models = list(dict.fromkeys(([current] if current else []) + policy.fallback_models))
        self.index = 0
        self.tries = 0  # failures on the current model
        self.failures = 0  # failures in a row, for the backoff
        self.rounds = 0  # times the whole chain was exhausted

    @property
    def model(self) -> str | None:
        return self.models[self.index] if self.models else None

    def next(self, kind: str) -> str | None | bool:
        """After a failure: the model to continue with (None: keep the current one), or False to give up."""
        self.failures += 1
        self.tries += 1
        if kind != "switch" and self.tries < self.policy.attempts:
            return None
        if len(self.models) <= 1 and kind != "switch":
            if not self.policy.forever:
                return False
            self.tries, self.rounds = 0, self.rounds + 1
            return None
        self.index, self.tries = self.index + 1, 0
        if self.index >= len(self.models):
            if not self.policy.forever:
                return False
            self.index, self.rounds = 0, self.rounds + 1
        return self.model

    def succeeded(self) -> None:
        self.failures = 0
