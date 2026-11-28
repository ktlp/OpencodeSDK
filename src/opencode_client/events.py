"""Server-sent event stream from OpenCode 2's `GET /api/event`, routed per session."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections import defaultdict
from typing import Awaitable, Callable, Iterable, Iterator

import httpx

log = logging.getLogger(__name__)

Handler = Callable[[dict], Awaitable[None] | None]


def parse_sse(lines: Iterable[str]) -> Iterator[dict]:
    data: list[str] = []
    for line in lines:
        if line == "":
            if data:
                yield json.loads("\n".join(data))
                data = []
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield json.loads("\n".join(data))


class EventBus:
    def __init__(
        self, client: httpx.AsyncClient, *, reconnect_delay: float = 0.5, read_timeout: float | None = 60
    ) -> None:
        """read_timeout: a stream quiet for this long is treated as dropped and reconnected (the
        on-connect callbacks then re-sync state, since events missed while disconnected are gone)."""
        self.client = client
        self.reconnect_delay = reconnect_delay
        self.read_timeout = read_timeout
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self._on_connect: list[Callable[[], Awaitable[None]]] = []
        self._task: asyncio.Task | None = None
        self.connected = asyncio.Event()

    def subscribe(self, session_id: str, handler: Handler) -> Callable[[], None]:
        self._handlers[session_id].append(handler)

        def unsubscribe() -> None:
            if handler in self._handlers[session_id]:
                self._handlers[session_id].remove(handler)

        return unsubscribe

    def add_on_connect(self, cb: Callable[[], Awaitable[None]]) -> Callable[[], None]:
        self._on_connect.append(cb)

        def remove() -> None:
            if cb in self._on_connect:
                self._on_connect.remove(cb)

        return remove

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run(self) -> None:
        while True:
            try:
                async with self.client.stream(
                    "GET", "/api/event", timeout=httpx.Timeout(10, read=self.read_timeout)
                ) as resp:
                    resp.raise_for_status()
                    self.connected.set()
                    for cb in list(self._on_connect):
                        await cb()  # a failed re-sync drops the stream: reconnect and retry it
                    data: list[str] = []
                    async for line in resp.aiter_lines():
                        if line == "":
                            if data:
                                await self._dispatch("\n".join(data))
                                data = []
                        elif line.startswith("data:"):
                            data.append(line[5:].lstrip(" "))
                    if data:
                        await self._dispatch("\n".join(data))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network errors, server restarts, bad payloads
                log.warning("event stream error, reconnecting: %r", e)
            self.connected.clear()
            await asyncio.sleep(self.reconnect_delay)

    async def _dispatch(self, raw: str) -> None:
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("unparsable event: %.200s", raw)
            return
        data = event.get("data")
        session_id = data.get("sessionID") if isinstance(data, dict) else None
        handlers = self._handlers.get(session_id or "*", []) + self._handlers.get("**", [])
        for handler in list(handlers):
            await self._call(handler, event)

    @staticmethod
    async def _call(fn: Callable, *args) -> None:
        try:
            result = fn(*args)
            if inspect.isawaitable(result):
                await result
        except Exception:
            log.exception("event handler failed")
