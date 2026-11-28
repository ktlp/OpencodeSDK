"""Start or connect to an opencode server, with the injection plugin loaded."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import tempfile
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from .events import EventBus
from .queue import InjectQueue

if TYPE_CHECKING:
    from .session import Session

DEFAULT_MODEL = ("opencode", "big-pickle")


def plugin_path() -> Path:
    return Path(str(resources.files("opencode_client") / "plugin" / "inject.ts"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class OpencodeServer:
    def __init__(
        self,
        http: httpx.AsyncClient,
        bus: EventBus,
        queue: InjectQueue,
        *,
        log_dir: Path = Path("logs"),
        model: tuple[str, str] = DEFAULT_MODEL,
        proc: asyncio.subprocess.Process | None = None,
    ) -> None:
        self.http = http
        self.url = str(http.base_url)
        self.bus = bus
        self.queue = queue
        self.log_dir = Path(log_dir)
        self.model = model
        self.proc = proc

    @classmethod
    async def start(
        cls,
        directory: Path | None = None,
        *,
        port: int | None = None,
        inject_root: Path | None = None,
        log_dir: Path = Path("logs"),
        model: tuple[str, str] = DEFAULT_MODEL,
        startup_timeout: float = 30,
        http_timeout: float = 30,
    ) -> "OpencodeServer":
        port = port or _free_port()
        inject_root = Path(inject_root) if inject_root else Path(tempfile.mkdtemp(prefix="opencode-inject-"))
        env = {
            **os.environ,
            "OPENCODE_INJECT_ROOT": str(inject_root),
            "OPENCODE_CONFIG_CONTENT": json.dumps({"plugin": [plugin_path().as_uri()]}),
        }
        proc = await asyncio.create_subprocess_exec(
            "opencode", "serve", "--port", str(port), "--hostname", "127.0.0.1",
            cwd=str(directory or Path.cwd()), env=env,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=http_timeout)
        server = cls(http, EventBus(http), InjectQueue(inject_root), log_dir=log_dir, model=model, proc=proc)
        try:
            await server._wait_healthy(startup_timeout)
            await server.bus.start()
            await asyncio.wait_for(server.bus.connected.wait(), startup_timeout)
        except BaseException:
            await server.close()
            raise
        return server

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        inject_root: Path,
        log_dir: Path = Path("logs"),
        model: tuple[str, str] = DEFAULT_MODEL,
        http_timeout: float = 30,
    ) -> "OpencodeServer":
        """Attach to a server you started yourself.

        It must have been started with the plugin loaded and OPENCODE_INJECT_ROOT=<inject_root>.
        """
        http = httpx.AsyncClient(base_url=url, timeout=http_timeout)
        server = cls(http, EventBus(http), InjectQueue(inject_root), log_dir=log_dir, model=model)
        await server._wait_healthy(10)
        await server.bus.start()
        await asyncio.wait_for(server.bus.connected.wait(), 10)
        return server

    async def session(self, session_id: str | None = None, *, on_permission=None) -> "Session":
        """Open an existing session, or create a new one when session_id is None."""
        from .session import Session

        if session_id is None:
            r = await self.http.post("/session", json={})
            r.raise_for_status()
            session_id = r.json()["id"]
        session = Session(self, session_id, on_permission=on_permission)
        await session.sync_status()
        return session

    async def _wait_healthy(self, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            if self.proc is not None and self.proc.returncode is not None:
                raise RuntimeError(f"opencode serve exited with code {self.proc.returncode}")
            try:
                if (await self.http.get("/global/health", timeout=2)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if loop.time() > deadline:
                raise TimeoutError("opencode server did not become healthy")
            await asyncio.sleep(0.2)

    async def close(self) -> None:
        await self.bus.stop()
        await self.http.aclose()
        if self.proc is not None and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()

    async def __aenter__(self) -> "OpencodeServer":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()
