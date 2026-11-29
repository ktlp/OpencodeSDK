"""A fake OpenCode 2 server and helpers for Session unit tests (no model, no network)."""
from __future__ import annotations

import asyncio
import json

import httpx

from opencode_client.events import EventBus
from opencode_client.server import OpencodeServer
from opencode_client.session import Session

SID = "ses_test"


class FakeServer:
    """Records requests and answers the endpoints Session uses."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict | None]] = []
        self.headers: list[httpx.Headers] = []
        self.fail_posts: set[str] = set()  # POST paths answered with 500
        self.fail_gets: set[str] = set()  # GET paths answered with 500
        self.raise_posts: dict[str, list[Exception]] = {}  # POST path -> exceptions raised in turn
        self.messages: list[dict] = []  # newest first, like the server
        self.page_size: int | None = None  # set to paginate GET /message
        self.active: dict = {}
        self.jobs: list[dict] = []
        self.inbox: list[dict] = []
        self.permissions: dict[str, list[dict]] = {}  # session id -> pending permission requests
        self.gates: dict[tuple[str, str], asyncio.Event] = {}  # (method, path) held until the event is set

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.005)  # behave like real I/O: yield to the event loop
        body = json.loads(request.content) if request.content else None
        method, path = request.method, request.url.path
        self.requests.append((method, path, body))
        self.headers.append(request.headers)
        if (gate := self.gates.get((method, path))) is not None:
            await gate.wait()
        if method == "POST" and self.raise_posts.get(path):
            raise self.raise_posts[path].pop(0)
        if method == "GET" and path in self.fail_gets:
            return httpx.Response(500, json={"error": "boom"})
        if method == "POST" and path in self.fail_posts:
            return httpx.Response(500, json={"error": "boom"})
        if method == "POST" and path == "/api/session":
            return httpx.Response(200, json={"data": {"id": SID}})
        if method == "POST" and path.endswith("/model"):
            return httpx.Response(204)
        if method == "POST" and path.endswith("/prompt"):
            return httpx.Response(200, json={"data": {"id": body["id"], "type": "user"}})
        if method == "POST" and path.endswith("/fork"):
            return httpx.Response(200, json={"data": {"id": "ses_fork"}})
        if method == "GET" and path.endswith("/message"):
            return self._messages_page(request)
        if path == "/api/session/active":
            return httpx.Response(200, json={"data": self.active})
        if path == "/api/experimental/job":
            return httpx.Response(200, json={"data": self.jobs})
        if method == "GET" and path.endswith("/permission"):
            return httpx.Response(200, json={"data": self.permissions.get(path.split("/")[3], [])})
        if path.endswith("/inbox"):
            return httpx.Response(200, json={"data": self.inbox})
        return httpx.Response(200, json={"data": {}})

    def _messages_page(self, request: httpx.Request) -> httpx.Response:
        if self.page_size is None:
            return httpx.Response(200, json={"data": self.messages, "cursor": {}})
        start = int(request.url.params.get("cursor") or 0)
        page = self.messages[start:start + self.page_size]
        return httpx.Response(200, json={"data": page, "cursor": {"next": str(start + self.page_size)}})

    def posts(self, path: str) -> list[dict | None]:
        return [b for m, p, b in self.requests if m == "POST" and p == path]


def ev(type_: str, sid: str = SID, **data) -> dict:
    return {"id": "evt_x", "type": type_, "data": {"sessionID": sid, **data}}


def run_events(msg_id: str, sid: str = SID) -> list[dict]:
    """A whole successful run started by inbox item msg_id."""
    return [
        ev("session.inbox.enqueued", sid, inboxID=msg_id),
        ev("session.execution.started", sid),
        ev("session.inbox.delivered", sid, inboxID=msg_id),
        ev("session.execution.succeeded", sid),
    ]


def job(status: str, sid: str = SID, jid: str = "job_1", child: str = "ses_child") -> dict:
    info = {"kind": "subagent", "id": jid, "sessionID": sid, "status": status, "time": {"started": 1},
            "childSessionID": child, "agent": "general", "description": "bg"}
    return {"id": "evt_j", "type": "experimental.job.updated", "data": {"info": info}}


def ASSISTANT(mid: str, text: str, created: int = 1) -> dict:
    return {"type": "assistant", "id": mid, "time": {"created": created},
            "content": [{"type": "text", "text": text}],
            "tokens": {"input": 1, "output": 1, "reasoning": 0, "cache": {"read": 0, "write": 0}}, "cost": 0}


async def until(pred, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not pred():
        if loop.time() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.005)


async def feed(session: Session, *events: dict) -> None:
    for e in events:
        await session._on_event(e)


async def settle(session: Session) -> None:
    """Let spawned work (callbacks, permission replies, tracked runs) finish."""
    await asyncio.sleep(0.05)
    if session._tasks:
        await asyncio.gather(*session._tasks, return_exceptions=True)


def make_session(tmp_path, fake: FakeServer | None = None, **session_kwargs):
    fake = fake or FakeServer()
    http = httpx.AsyncClient(base_url="http://fake", transport=httpx.MockTransport(fake))
    server = OpencodeServer(http, EventBus(http), directory=tmp_path, log_dir=tmp_path / "logs", model="openai/m")
    return fake, server, Session(server, SID, **session_kwargs)


def kinds(session: Session) -> list[str]:
    return [r["kind"] for r in session.log.read()]
