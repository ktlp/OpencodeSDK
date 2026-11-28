"""One opencode session: prompt, log, inject, fork, compact."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Awaitable, Callable

from .log import SessionLog

if TYPE_CHECKING:
    from .server import OpencodeServer

PermissionCallback = Callable[[dict], Awaitable[str] | str]


class RunError(Exception):
    def __init__(self, error: dict) -> None:
        super().__init__(error.get("data", {}).get("message") or error.get("name") or str(error))
        self.error = error


class SessionBusyError(Exception):
    pass


@dataclass
class Turn:
    message_ids: list[str]
    text: str
    reasoning: str
    tool_calls: list[dict]
    tokens: dict
    cost: float
    messages: list[dict] = field(repr=False)

    @classmethod
    def from_messages(cls, messages: list[dict]) -> "Turn":
        text, reasoning, tools = [], [], []
        tokens: dict = {}
        cost = 0.0
        for m in messages:
            info = m["info"]
            cost += info.get("cost") or 0
            _add_tokens(tokens, info.get("tokens") or {})
            for p in m["parts"]:
                if p["type"] == "text":
                    text.append(p.get("text", ""))
                elif p["type"] == "reasoning":
                    reasoning.append(p.get("text", ""))
                elif p["type"] == "tool":
                    tools.append({"tool": p["tool"], "callID": p.get("callID"), "state": p.get("state", {})})
        return cls(
            message_ids=[m["info"]["id"] for m in messages],
            text="\n".join(t for t in text if t),
            reasoning="\n".join(r for r in reasoning if r),
            tool_calls=tools,
            tokens=tokens,
            cost=cost,
            messages=messages,
        )


def _add_tokens(acc: dict, tokens: dict) -> None:
    for k, v in tokens.items():
        if isinstance(v, dict):
            _add_tokens(acc.setdefault(k, {}), v)
        elif isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + v


class Session:
    def __init__(self, server: "OpencodeServer", session_id: str, *, on_permission: PermissionCallback | None = None):
        self.server = server
        self.id = session_id
        self.on_permission = on_permission
        self.log = SessionLog(server.log_dir / f"{session_id}.jsonl")
        self.busy = False
        self._idle = asyncio.Event()
        self._idle.set()
        self._run_error: dict | None = None
        self._unsubscribe = server.bus.subscribe(session_id, self._on_event)
        server.bus.add_on_connect(self.sync_status)

    # ---- events -------------------------------------------------------
    async def _on_event(self, event: dict) -> None:
        self.log.write("event", event=event)
        etype = event.get("type")
        props = event.get("properties") or {}
        if etype == "session.status":
            if (props.get("status") or {}).get("type") == "idle":
                await self._set_idle()
            else:
                self._set_busy()
        elif etype == "session.idle":
            await self._set_idle()
        elif etype == "session.error":
            self._run_error = props.get("error") or {"name": "UnknownError"}

    def _set_busy(self) -> None:
        self.busy = True
        self._idle.clear()

    async def _set_idle(self) -> None:
        self.busy = False
        self._idle.set()

    async def sync_status(self) -> None:
        """Re-read busy/idle from the server (used at startup and after the event stream reconnects)."""
        statuses = (await self.server.http.get("/session/status")).json()
        status = statuses.get(self.id)
        if status and status.get("type") != "idle":
            self._set_busy()
        else:
            await self._set_idle()

    # ---- API ----------------------------------------------------------
    async def messages(self) -> list[dict]:
        r = await self.server.http.get(f"/session/{self.id}/message")
        r.raise_for_status()
        return r.json()

    async def wait_idle(self, timeout: float | None = None) -> None:
        await asyncio.wait_for(self._idle.wait(), timeout)

    async def prompt(
        self,
        text: str,
        *,
        model: tuple[str, str] | None = None,
        system: str | None = None,
        wait: bool = True,
    ) -> Turn | None:
        before = {m["info"]["id"] for m in await self.messages()}
        provider, model_id = model or self.server.model
        body: dict = {
            "model": {"providerID": provider, "modelID": model_id},
            "parts": [{"type": "text", "text": text}],
        }
        if system is not None:
            body["system"] = system
        self._run_error = None
        self._set_busy()
        r = await self.server.http.post(f"/session/{self.id}/prompt_async", json=body)
        if r.is_error:
            await self.sync_status()
            r.raise_for_status()
        if not wait:
            return None
        await self.wait_idle()
        new = [m for m in await self.messages() if m["info"]["id"] not in before and m["info"]["role"] == "assistant"]
        turn = Turn.from_messages(new)
        self.log.write(
            "turn",
            message_ids=turn.message_ids, text=turn.text, reasoning=turn.reasoning,
            tool_calls=turn.tool_calls, tokens=turn.tokens, cost=turn.cost, messages=turn.messages,
        )
        return turn

    def close(self) -> None:
        self._unsubscribe()
