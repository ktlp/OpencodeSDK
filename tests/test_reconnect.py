"""Reconnects and re-syncs, server crashes, permission requests asked while disconnected."""
import asyncio

import httpx
import pytest

from opencode_client.autocontinue import AutoContinue
from opencode_client.events import EventBus
from opencode_client.server import OpencodeServer
from opencode_client.session import RunError, ServerExitedError, Session, SessionClosedError

from .fakes import ASSISTANT, SID, FakeServer, ev, feed, make_session, run_events, settle, until

PROMPT = f"/api/session/{SID}/prompt"


async def start_prompt(srv, session, **kwargs):
    task = asyncio.create_task(session.prompt("hi", **kwargs))
    await until(lambda: srv.posts(PROMPT))
    return task, srv.posts(PROMPT)[-1]["id"]


async def test_failure_missed_while_disconnected_raises(tmp_path):
    calls = []
    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(lambda s: calls.append(1) or False))
    task, mid = await start_prompt(srv, session)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid))
    # the run fails while the event stream is down: only the message history knows
    srv.messages = [{"type": "idle", "id": "msg_idle", "time": {"created": 5}, "outcome": "failed",
                     "error": {"type": "provider.quota", "message": "limit"}},
                    ASSISTANT("msg_a", "partial", created=3)]
    srv.active = {}
    await session.resync()
    with pytest.raises(RunError) as err:
        await asyncio.wait_for(task, 2)
    assert err.value.error["type"] == "provider.quota" and calls == []


async def test_resync_keeps_inflight_quiet_inject_quiet(fake_session):
    srv, session = fake_session
    gate = srv.gates[("POST", PROMPT)] = asyncio.Event()
    task = asyncio.create_task(session.inject("fyi"))
    await until(lambda: srv.posts(PROMPT))
    await session.resync()
    assert session.idle
    gate.set()
    await asyncio.wait_for(task, 2)
    assert session.idle


async def test_resync_does_not_revive_delivered_inflight_send(fake_session):
    srv, session = fake_session
    gate = srv.gates[("POST", PROMPT)] = asyncio.Event()
    task, mid = await start_prompt(srv, session)
    await feed(session, *run_events(mid))  # whole run done before the POST response arrives
    await session.resync()
    gate.set()
    await asyncio.wait_for(task, 2)
    assert session.idle


async def test_resync_reads_jobs_then_inbox_then_active(fake_session):
    srv, session = fake_session
    await session.resync()
    gets = [p for m, p, _ in srv.requests if m == "GET"]
    order = [gets.index(p) for p in ("/api/experimental/job", f"/api/session/{SID}/inbox", "/api/session/active")]
    assert order == sorted(order)


async def test_events_during_resync_are_not_overwritten(fake_session):
    srv, session = fake_session
    srv.active = {SID: {}}  # snapshot says running...
    gate = srv.gates[("GET", "/api/experimental/job")] = asyncio.Event()
    task = asyncio.create_task(session.resync())
    await until(lambda: any(p == "/api/experimental/job" for _, p, _ in srv.requests))
    await feed(session, ev("session.execution.started"), ev("session.execution.succeeded"))  # ...but it ended
    gate.set()
    await asyncio.wait_for(task, 2)
    assert not session.state.running and session.idle


async def test_prompt_timeout(fake_session):
    srv, session = fake_session
    with pytest.raises(TimeoutError):
        await session.prompt("x", timeout=0.1)


async def test_close_releases_waiting_prompt(fake_session):
    srv, session = fake_session
    task, _ = await start_prompt(srv, session)
    session.close()
    with pytest.raises(SessionClosedError):
        await asyncio.wait_for(task, 2)


async def test_server_exit_fails_waiters(fake_session):
    srv, session = fake_session
    task, _ = await start_prompt(srv, session)
    await session.server._fail_sessions(ServerExitedError("opencode serve exited with code -9"))
    with pytest.raises(ServerExitedError):
        await asyncio.wait_for(task, 2)


async def test_resync_answers_pending_permissions_once(fake_session):
    srv, session = fake_session
    request = {"id": "per_1", "sessionID": SID, "action": "external_directory", "resources": ["/etc"]}
    srv.permissions = {SID: [request]}
    await session.resync()
    await settle(session)
    assert srv.posts(f"/api/session/{SID}/permission/per_1/reply") == [{"decision": "reject"}]
    await session.resync()
    await feed(session, ev("permission.asked", **{k: v for k, v in request.items() if k != "sessionID"}))
    await settle(session)
    assert srv.posts(f"/api/session/{SID}/permission/per_1/reply") == [{"decision": "reject"}]


async def test_on_connect_failure_reconnects():
    calls = {"stream": 0, "cb": 0}

    class Forever(httpx.AsyncByteStream):  # a stream that stays open, like a healthy server
        async def __aiter__(self):
            await asyncio.Event().wait()
            yield b""

    def handler(request):
        calls["stream"] += 1
        return httpx.Response(200, stream=Forever())

    client = httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler))
    bus = EventBus(client, reconnect_delay=0.01)

    async def flaky_resync():
        calls["cb"] += 1
        if calls["cb"] == 1:
            raise httpx.ReadTimeout("server busy")

    bus.add_on_connect(flaky_resync)
    await bus.start()
    await until(lambda: calls["cb"] >= 2)  # the failed resync dropped the stream and was retried
    await bus.stop()
    assert calls["stream"] >= 2


@pytest.fixture
def fake_session(tmp_path):
    srv, _, session = make_session(tmp_path)
    return srv, session
