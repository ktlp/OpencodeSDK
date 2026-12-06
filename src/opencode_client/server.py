"""Start or connect to an OpenCode 2 server (`opencode serve`)."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import socket
import weakref
from pathlib import Path
from typing import IO, TYPE_CHECKING

import httpx

from .events import EventBus
from .model import ModelRef

if TYPE_CHECKING:
    from .autocontinue import AutoContinue
    from .resilience import Resilience
    from .session import BackgroundCallback, PermissionCallback, Session
    from .tracing import SpanBackend

AUTH_USER = "opencode"
_logger = logging.getLogger(__name__)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class OpencodeServer:
    def __init__(
        self,
        http: httpx.AsyncClient,
        bus: EventBus,
        *,
        directory: Path | None = None,
        log_dir: Path = Path("logs"),
        model: "str | ModelRef | None" = None,
        proc: asyncio.subprocess.Process | None = None,
        password: str | None = None,
        tracer: "SpanBackend | None" = None,
    ) -> None:
        self.http = http
        self.url = str(http.base_url)
        self.bus = bus
        self.directory = Path(directory) if directory else None
        self.log_dir = Path(log_dir)
        self.model = ModelRef.parse(model) if model else None
        self.proc = proc
        self.password = password
        self.tracer = tracer  # every session of this server is traced when set
        self.flush_timeout = 10.0  # close() waits at most this long for the tracer to export
        self._server_log: IO[bytes] | None = None
        self._sessions: "weakref.WeakSet[Session]" = weakref.WeakSet()
        self._watcher: asyncio.Task | None = None
        self._closing = False
        self.restart = False  # start(restart=True): respawn `opencode serve` when it exits
        self.restarts = 0  # times it was respawned
        self._port: int | None = None
        self.healthy = asyncio.Event()  # cleared while the server is down and being restarted
        self.healthy.set()

    @classmethod
    async def start(
        cls,
        directory: Path | None = None,
        *,
        port: int | None = None,
        password: str | None = None,
        log_dir: Path = Path("logs"),
        model: "str | ModelRef | None" = None,
        startup_timeout: float = 30,
        http_timeout: float = 30,
        tracer: "SpanBackend | None" = None,
        restart: bool = True,
    ) -> "OpencodeServer":
        """Spawn `opencode serve` in `directory`; its output goes to <log_dir>/opencode-server.log.

        restart=True: if the process exits, it is started again on the same port; sessions
        re-sync, and a run that was in progress fails with RunError(server.exited), or is
        continued when the session has a Resilience policy. restart=False: everything waiting
        raises ServerExitedError.
        """
        port = port or _free_port()
        password = password or secrets.token_urlsafe(24)
        directory = Path(directory or Path.cwd())
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        server_log = open(log_dir / "opencode-server.log", "ab")
        http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", auth=(AUTH_USER, password), timeout=http_timeout)
        server = cls(http, EventBus(http), directory=directory, log_dir=log_dir, model=model,
                     password=password, tracer=tracer)
        server._server_log = server_log
        server._port = port
        server.restart = restart
        try:
            server.proc = await server._spawn()
        except BaseException:
            await http.aclose()
            server_log.close()
            raise
        try:
            await server._wait_healthy(startup_timeout)
            await server.bus.start()
            await asyncio.wait_for(server.bus.connected.wait(), startup_timeout)
        except BaseException:
            await server.close()
            raise
        server._watcher = asyncio.create_task(server._watch_process())
        return server

    async def _spawn(self) -> asyncio.subprocess.Process:
        return await asyncio.create_subprocess_exec(
            "opencode", "serve", "--port", str(self._port), "--hostname", "127.0.0.1",
            cwd=str(self.directory), env={**os.environ, "OPENCODE_SERVER_PASSWORD": self.password},
            stdout=self._server_log, stderr=asyncio.subprocess.STDOUT,
        )

    async def _watch_process(self) -> None:
        """If `opencode serve` dies: restart it (restart=True), or fail everything waiting."""
        while True:
            code = await self.proc.wait()
            if self._closing:
                return
            if not self.restart:
                from .session import ServerExitedError

                await self._fail_sessions(ServerExitedError(
                    f"opencode serve exited with code {code} (see {self.log_dir / 'opencode-server.log'})"))
                return
            self.healthy.clear()
            self.bus.connected.clear()  # set again once the event stream reconnects to the new process
            _logger.warning("opencode serve exited with code %s; restarting it", code)
            for session in list(self._sessions):
                await session._server_lost(code)
            delay = 1.0
            while not self._closing:
                try:
                    self.proc = await self._spawn()
                    await self._wait_healthy(60)
                    await asyncio.wait_for(self.bus.connected.wait(), 60)
                    break
                except (Exception, asyncio.TimeoutError) as e:
                    _logger.warning("restarting opencode serve failed (%r); retrying in %.0fs", e, delay)
                    if self.proc.returncode is None:
                        self.proc.kill()
                        await self.proc.wait()
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 60.0)
            self.restarts += 1
            self.healthy.set()
            for session in list(self._sessions):
                await session._notify()

    async def _fail_sessions(self, exc: BaseException) -> None:
        for session in list(self._sessions):
            await session._fail(exc)

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        password: str,
        directory: Path | None = None,
        log_dir: Path = Path("logs"),
        model: "str | ModelRef | None" = None,
        http_timeout: float = 30,
        tracer: "SpanBackend | None" = None,
    ) -> "OpencodeServer":
        """Attach to a server you started yourself (with OPENCODE_SERVER_PASSWORD=<password>)."""
        http = httpx.AsyncClient(base_url=url, auth=(AUTH_USER, password), timeout=http_timeout)
        server = cls(http, EventBus(http), directory=directory, log_dir=log_dir, model=model, password=password,
                     tracer=tracer)
        try:
            await server._wait_healthy(10)
            await server.bus.start()
            await asyncio.wait_for(server.bus.connected.wait(), 10)
        except BaseException:
            await server.close()
            raise
        return server

    async def session(
        self,
        session_id: str | None = None,
        *,
        agent: str | None = None,
        model: "str | ModelRef | None" = None,
        on_permission: "PermissionCallback | None" = None,
        on_background: "BackgroundCallback | None" = None,
        auto_continue: "AutoContinue | None" = None,
        resilience: "Resilience | None" = None,
    ) -> "Session":
        """Open an existing session, or create a new one when session_id is None.

        A new session runs `agent` (an agent id from opencode.json, see `opencode_client.agents`;
        default: opencode's `build` agent) with `model`. Without `model`, an agent session uses the
        agent's own model, and an agent-less one the server's default model.
        """
        from .session import Session

        if session_id is None:
            r = await self.http.post("/api/session", json={"agent": agent} if agent else {})
            r.raise_for_status()
            session_id = r.json()["data"]["id"]
            chosen = ModelRef.parse(model) if model else (None if agent else self.model)
            if chosen is not None:
                r = await self.http.post(f"/api/session/{session_id}/model", json={"model": chosen.to_json()})
                r.raise_for_status()
        elif agent or model:
            raise ValueError("agent and model apply to new sessions only")
        session = Session(self, session_id, on_permission=on_permission, on_background=on_background,
                          auto_continue=auto_continue, resilience=resilience)
        await session.resync()
        return session

    async def _wait_healthy(self, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            if self.proc is not None and self.proc.returncode is not None:
                raise RuntimeError(f"opencode serve exited with code {self.proc.returncode} "
                                   f"(see {self.log_dir / 'opencode-server.log'})")
            try:
                r = await self.http.get("/api/info", timeout=2)
                if r.status_code == 200:
                    return
                if r.status_code == 401:
                    raise PermissionError("opencode server rejected the password")
            except httpx.HTTPError:
                pass
            if loop.time() > deadline:
                raise TimeoutError("opencode server did not become healthy")
            await asyncio.sleep(0.2)

    async def close(self) -> None:
        self._closing = True
        for session in list(self._sessions):
            session.close()
        if self._watcher is not None:
            self._watcher.cancel()
        await self.bus.stop()
        await self.http.aclose()
        if self.proc is not None and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        if self._server_log is not None:
            self._server_log.close()
            self._server_log = None
        if self.tracer is not None:  # last: an unreachable MLflow must not keep opencode running
            try:
                await asyncio.wait_for(asyncio.to_thread(self.tracer.flush), self.flush_timeout)
            except asyncio.TimeoutError:
                _logger.warning("tracer flush did not finish within %ss; traces may be incomplete",
                                self.flush_timeout)
            except Exception:
                _logger.warning("flushing the tracer failed", exc_info=True)

    async def __aenter__(self) -> "OpencodeServer":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()
