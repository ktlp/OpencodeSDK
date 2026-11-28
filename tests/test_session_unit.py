"""Session behaviour against a fake OpenCode 2 server (no model, no network)."""
import asyncio

import httpx
import pytest

from opencode_client.events import EventBus
from opencode_client.server import OpencodeServer
from opencode_client.session import RunError, SessionBusyError

from .fakes import ASSISTANT, SID, FakeServer, ev, feed, job, kinds, make_session, run_events, until

PROMPT = f"/api/session/{SID}/prompt"


@pytest.fixture
def fake(tmp_path):
    return make_session(tmp_path)


async def start_prompt(srv, session, text="hi", **kwargs):
    task = asyncio.create_task(session.prompt(text, **kwargs))
    await until(lambda: srv.posts(PROMPT) or task.done())
    return task, srv.posts(PROMPT)[-1]["id"] if srv.posts(PROMPT) else None


async def test_prompt_sends_steer_with_client_id_and_returns_turn(fake):
    srv, _, session = fake
    task, _ = await start_prompt(srv, session)
    [body] = srv.posts(PROMPT)
    assert body["id"].startswith("msg_") and body["text"] == "hi"
    assert body["delivery"] == "steer" and body["resume"] is True
    srv.messages = [ASSISTANT("msg_a", "hello")]
    await feed(session, *run_events(body["id"]))
    turn = await asyncio.wait_for(task, 2)
    assert turn.text == "hello" and session.idle
    assert kinds(session).count("turn") == 1


async def test_concurrent_prompt_raises_busy(fake):
    _, _, session = fake
    first = asyncio.create_task(session.prompt("a"))
    await asyncio.sleep(0)  # first is now suspended at its first await
    with pytest.raises(SessionBusyError):
        await session.prompt("b")
    first.cancel()


async def test_failed_run_raises_first_error(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid),
               ev("session.step.failed", error={"type": "provider.free-limit", "retryAfterMs": 5}),
               ev("session.execution.failed", error={"type": "other"}))
    with pytest.raises(RunError) as err:
        await asyncio.wait_for(task, 2)
    assert err.value.error["type"] == "provider.free-limit"
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["error"]["type"] == "provider.free-limit"


async def test_interrupted_run_raises(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid), ev("session.execution.interrupted"))
    with pytest.raises(RunError) as err:
        await asyncio.wait_for(task, 2)
    assert err.value.error == {"type": "session.interrupted"}


@pytest.mark.parametrize("until_", ["tree", "session"])
async def test_prompt_waits_for_background_jobs(fake, until_):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session, until=until_)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid), job("running"), ev("session.execution.succeeded"))
    await asyncio.sleep(0.05)
    if until_ == "session":
        assert task.done()
        return
    assert not task.done() and len(session.state.jobs) == 1
    await feed(session, ev("session.inbox.enqueued", inboxID="msg_bg"), job("completed"))
    await asyncio.sleep(0.05)
    assert not task.done()  # the background result has not woken the parent yet
    await feed(session, ev("session.execution.started"), ev("session.inbox.delivered", inboxID="msg_bg"),
               ev("session.execution.succeeded"))
    await asyncio.wait_for(task, 2)


async def test_resync_after_missed_end_releases_prompt(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid))
    await asyncio.sleep(0.05)
    assert not task.done()
    srv.active = {}  # the run ended while the event stream was down
    await session.resync()
    await asyncio.wait_for(task, 2)
    assert "resync" in kinds(session)


async def test_prompt_with_model_sets_model_first(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session, "x", model="openai/gpt-6.2-sol#high")
    paths = [p for m, p, _ in srv.requests if m == "POST"]
    assert paths == [f"/api/session/{SID}/model", PROMPT]
    assert srv.posts(f"/api/session/{SID}/model") == [
        {"model": {"providerID": "openai", "id": "gpt-6.2-sol", "variant": "high"}}]
    await feed(session, *run_events(mid))
    await asyncio.wait_for(task, 2)


async def test_child_events_are_logged_and_foreign_ones_are_not(fake):
    _, _, session = fake
    await feed(session, ev("session.created", "ses_child", parentID=SID),
               ev("session.step.started", "ses_child"), ev("session.step.started", "ses_other"))
    logged = [r["event"]["data"]["sessionID"] for r in session.log.read() if r["kind"] == "event"]
    assert logged == ["ses_child", "ses_child"]


async def test_send_http_error_forgets_message(fake):
    srv, _, session = fake
    srv.fail_posts.add(PROMPT)
    with pytest.raises(httpx.HTTPStatusError):
        await session.prompt("x")
    assert session.idle


async def test_messages_follows_pages(fake):
    srv, _, session = fake
    srv.messages = [ASSISTANT(f"msg_{i}", str(i), created=10 - i) for i in range(5)]
    srv.page_size = 2
    session._page_size = 2
    assert [m["id"] for m in await session.messages()] == [f"msg_{i}" for i in range(5)]


async def test_close_unsubscribes(fake):
    _, server, session = fake
    session.close()
    await server.bus._dispatch('{"type": "session.step.started", "data": {"sessionID": "%s"}}' % SID)
    assert kinds(session) == []


async def test_server_session_sets_model_and_uses_basic_auth(tmp_path):
    srv = FakeServer()
    http = httpx.AsyncClient(base_url="http://fake", auth=("opencode", "pw"), transport=httpx.MockTransport(srv))
    server = OpencodeServer(http, EventBus(http), log_dir=tmp_path / "logs", model="openai/m")
    session = await server.session()
    assert session.id == SID
    posts = [(p, b) for m, p, b in srv.requests if m == "POST"]
    assert posts == [("/api/session", {}), (f"/api/session/{SID}/model", {"model": {"providerID": "openai", "id": "m"}})]
    assert all(h["authorization"].startswith("Basic ") for h in srv.headers)
    job_params = [p for m, p, _ in srv.requests if p == "/api/experimental/job"]
    assert job_params  # resync ran
