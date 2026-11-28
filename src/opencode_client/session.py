"""One opencode session: prompt, log, inject, fork, compact."""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Awaitable, Callable

from .log import SessionLog
from .queue import InjectItem, find_marker_ids, format_marker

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
        # Set when we start a run (prompt / wake drain): idle signals are ignored until the server
        # reports busy, so a stale or duplicated idle event can't end our wait early.
        self._awaiting_busy = False
        self._run_error: dict | None = None
        self._errored = asyncio.Event()
        self._delivered: set[str] = set()
        self._compacted = asyncio.Event()
        self._children: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        self._unsubscribe = [
            server.bus.subscribe(session_id, self._on_event),
            server.bus.subscribe("**", self._watch_children),
        ]
        server.bus.add_on_connect(self.sync_status)

    # ---- events -------------------------------------------------------
    async def _on_event(self, event: dict) -> None:
        self.log.write("event", event=event)
        etype = event.get("type")
        props = event.get("properties") or {}
        if etype == "session.status":
            st = props.get("status") or {}
            if st.get("type") == "idle":
                await self._on_idle_signal()
            elif st.get("type") == "retry" and st.get("action"):
                await self._abort_for_action(st)
            else:
                self._awaiting_busy = False
                self._set_busy()
        elif etype == "session.idle":
            await self._on_idle_signal()
        elif etype == "session.error":
            self._record_error(props.get("error") or {"name": "UnknownError"})
            await self.sync_status()  # a run that fails before it starts emits no idle event
        elif etype == "message.part.updated":
            self._log_tool_deliveries(props.get("part") or {})
        elif etype == "session.compacted":
            self._compacted.set()
        elif etype == "permission.asked":
            self._spawn(self._answer_permission(props))

    async def _watch_children(self, event: dict) -> None:
        """Track subagent sessions (the `task` tool) started from this session or its subagents."""
        if event.get("type") != "session.created":
            return
        info = (event.get("properties") or {}).get("info") or {}
        child = info.get("id")
        if child and child not in self._children and info.get("parentID") in self._children | {self.id}:
            self._children.add(child)
            self._unsubscribe.append(self.server.bus.subscribe(child, self._on_child_event))
            self.log.write("event", event=event)

    async def _on_child_event(self, event: dict) -> None:
        """Subagent events: log them, and answer their permission requests (or their run blocks)."""
        self.log.write("event", event=event)
        if event.get("type") == "permission.asked":
            self._spawn(self._answer_permission(event.get("properties") or {}))

    def _spawn(self, coro) -> None:
        """Run slow work (e.g. a permission callback waiting on a human) without blocking event dispatch."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _record_error(self, error: dict) -> None:
        if self._run_error is None:  # keep the first (root-cause) error of the run
            self._run_error = error
        self._errored.set()

    async def _answer_permission(self, request: dict) -> None:
        decision, error = "reject", None
        if self.on_permission is not None:
            try:
                result = self.on_permission(request)
                decision = await result if inspect.isawaitable(result) else result
                if decision not in ("once", "always", "reject"):
                    raise ValueError(f"invalid permission decision: {decision!r}")
            except Exception as e:
                decision, error = "reject", repr(e)
        sid = request.get("sessionID") or self.id
        await self.server.http.post(f"/session/{sid}/permissions/{request['id']}", json={"response": decision})
        self.log.write("permission", request=request, decision=decision, **({"error": error} if error else {}))

    async def _abort_for_action(self, status: dict) -> None:
        """opencode retries forever on errors that need the user (e.g. free-tier limit): give up instead."""
        self._record_error({"name": "RetryRequiresAction",
                            "data": {"message": status.get("message"), "action": status.get("action")}})
        try:
            await self.server.http.post(f"/session/{self.id}/abort")
        finally:
            self._awaiting_busy = False
            await self._become_idle()

    def _log_tool_deliveries(self, part: dict) -> None:
        state = part.get("state") or {}
        if part.get("type") != "tool" or state.get("status") != "completed":
            return
        for item_id in find_marker_ids(str(state.get("output", ""))):
            if item_id not in self._delivered:
                self._delivered.add(item_id)
                self.log.write("inject.delivered", id=item_id, via="tool_result",
                               callID=part.get("callID"), tool=part.get("tool"))

    def _set_busy(self) -> None:
        self.busy = True
        self._idle.clear()

    async def _on_idle_signal(self) -> None:
        if not self._awaiting_busy:
            await self._become_idle()

    async def _become_idle(self) -> None:
        """Deliver leftover injections first, then release wait_idle() (unless a wake run started)."""
        started_wake = False
        try:
            started_wake = await self._drain()
        finally:
            if not started_wake:
                self.busy = False
                self._idle.set()
        if not started_wake and self.server.queue.pending(self.id):
            await self._become_idle()  # an inject() raced with the drain while we still looked busy

    async def _drain(self) -> bool:
        """Send queued items as a message. Items are deleted only after the server accepted them.

        Returns True if a wake item started a new run.
        """
        while items := self.server.queue.claim_all(self.id, keep=True):
            parts = [{"type": "text", "text": format_marker(i).lstrip("\n")} for i in items]
            provider, model_id = self.server.model
            body: dict = {"model": {"providerID": provider, "modelID": model_id}, "parts": parts}
            wake = any(i.wake for i in items)
            try:
                if wake:
                    self._awaiting_busy = True
                    self._set_busy()
                    r = await self.server.http.post(f"/session/{self.id}/prompt_async", json=body)
                else:
                    body["noReply"] = True
                    r = await self.server.http.post(f"/session/{self.id}/message", json=body)
                r.raise_for_status()
            except BaseException:
                self._awaiting_busy = False
                self.server.queue.release(self.id, items)
                raise
            self.server.queue.ack(self.id, items)
            for i in items:
                self._delivered.add(i.id)
                self.log.write("inject.delivered", id=i.id, via="message")
            if wake:
                return True
        return False

    async def sync_status(self) -> None:
        """Re-read busy/idle from the server (startup, event-stream reconnect, after an error)."""
        statuses = (await self.server.http.get("/session/status")).json()
        status = statuses.get(self.id)
        self._awaiting_busy = False
        if status and status.get("type") != "idle":
            self._set_busy()
        else:
            await self._become_idle()

    # ---- API ----------------------------------------------------------
    async def messages(self) -> list[dict]:
        r = await self.server.http.get(f"/session/{self.id}/message")
        r.raise_for_status()
        return r.json()

    async def wait_idle(self, timeout: float | None = None) -> None:
        await asyncio.wait_for(self._idle.wait(), timeout)

    async def inject(self, text: str, *, wake: bool = False) -> InjectItem:
        """Put outside information in front of the model.

        Busy: the plugin appends it to the next tool result (before the model's next action).
        Idle, or the run ends first: sent as a message; wake=True makes the model respond now.
        If sending fails the item stays queued and the error is raised.
        """
        item = self.server.queue.enqueue(self.id, text, wake=wake)
        self.log.write("inject.queued", id=item.id, text=text, wake=wake)
        if not self.busy:
            await self._drain()
        return item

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
        self._errored.clear()
        self._awaiting_busy = True
        self._set_busy()
        r = await self.server.http.post(f"/session/{self.id}/prompt_async", json=body)
        if r.is_error:
            await self.sync_status()
            r.raise_for_status()
        if not wait:
            return None
        await self.wait_idle()
        if self._run_error is not None:
            error, self._run_error = self._run_error, None
            self.log.write("turn", error=error)
            raise RunError(error)
        new = [m for m in await self.messages() if m["info"]["id"] not in before and m["info"]["role"] == "assistant"]
        turn = Turn.from_messages(new)
        self.log.write(
            "turn",
            message_ids=turn.message_ids, text=turn.text, reasoning=turn.reasoning,
            tool_calls=turn.tool_calls, tokens=turn.tokens, cost=turn.cost, messages=turn.messages,
        )
        return turn

    def _require_idle(self, action: str) -> None:
        if self.busy:
            raise SessionBusyError(f"cannot {action} session {self.id} while a run is in progress")

    async def fork(self, at_message_id: str | None = None) -> "Session":
        """Branch this conversation (at a message, or at its end) into a new session."""
        self._require_idle("fork")
        body = {"messageID": at_message_id} if at_message_id else {}
        r = await self.server.http.post(f"/session/{self.id}/fork", json=body)
        r.raise_for_status()
        child = Session(self.server, r.json()["id"], on_permission=self.on_permission)
        for s in (self, child):
            s.log.write("fork", parent=self.id, child=child.id, at_message_id=at_message_id)
        return child

    async def compact(self, model: tuple[str, str] | None = None, *, timeout: float = 300) -> None:
        """Summarize the conversation with opencode's compaction to free context.

        Raises RunError if compaction fails (opencode's summarize returns 200 even then).
        """
        self._require_idle("compact")
        provider, model_id = model or self.server.model
        self._compacted.clear()
        self._errored.clear()
        self._run_error = None
        r = await self.server.http.post(
            f"/session/{self.id}/summarize", json={"providerID": provider, "modelID": model_id}, timeout=timeout)
        r.raise_for_status()
        done, pending = await asyncio.wait(
            [asyncio.ensure_future(self._compacted.wait()), asyncio.ensure_future(self._errored.wait())],
            timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        for f in pending:
            f.cancel()
        if not self._compacted.is_set():
            error, self._run_error = self._run_error, None
            if error is None:
                raise TimeoutError(f"compaction of {self.id} did not finish within {timeout}s")
            raise RunError(error)
        self.log.write("compact", model=[provider, model_id])

    def close(self) -> None:
        for unsubscribe in self._unsubscribe:
            unsubscribe()
