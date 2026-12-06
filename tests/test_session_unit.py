"""Session behaviour against a fake OpenCode 2 server (no model, no network)."""
import asyncio

import httpx
import pytest

from opencode_client.events import EventBus
from opencode_client.server import OpencodeServer
from opencode_client.session import RunError, SessionBusyError

from .fakes import (ASSISTANT, SID, FakeServer, ev, feed, job, kinds, make_session, run_events, settle,
                    start_prompt, until)

PROMPT = f"/api/session/{SID}/prompt"


@pytest.fixture
def fake(tmp_path):
    return make_session(tmp_path)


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
    bg_result = {"type": "synthetic", "payload": {"text": '<background-result kind="subagent">ok'}}
    await feed(session, ev("session.inbox.enqueued", inboxID="msg_bg", item=bg_result), job("completed"))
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
    assert kinds(session) == ["closed"]  # no event recorded after close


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


# ---- inject and background -------------------------------------------------

async def test_inject_while_running_steers_without_resume(fake):
    srv, _, session = fake
    await feed(session, ev("session.execution.started"))
    mid = await session.inject("price is 42")
    [body] = srv.posts(PROMPT)
    assert body == {"id": mid, "text": "price is 42", "delivery": "steer", "resume": False}
    delivered = ev("session.inbox.delivered", inboxID=mid)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), delivered, delivered)
    records = [r for r in session.log.read() if r["kind"].startswith("inject.")]
    assert [(r["kind"], r["id"]) for r in records] == [("inject.queued", mid), ("inject.delivered", mid)]


async def test_inject_wake_when_idle_starts_tracked_run(fake):
    srv, _, session = fake
    mid = await session.inject("go", wake=True)
    assert srv.posts(PROMPT)[-1]["resume"] is True
    assert not session.idle
    srv.messages = [ASSISTANT("msg_a", "went")]
    await feed(session, *run_events(mid))
    await settle(session)
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["text"] == "went"


@pytest.mark.parametrize("text", ["", "  \n"])
async def test_inject_rejects_empty_text(fake, text):
    srv, _, session = fake
    with pytest.raises(ValueError):
        await session.inject(text)
    assert srv.posts(PROMPT) == []


async def test_send_retries_with_same_id(fake):
    srv, _, session = fake
    srv.raise_posts[PROMPT] = [httpx.ConnectError("down"), httpx.ConnectError("down")]
    mid = await session.inject("x")
    bodies = srv.posts(PROMPT)
    assert len(bodies) == 3 and {b["id"] for b in bodies} == {mid}


async def test_failed_inject_does_not_leave_session_busy(fake):
    srv, _, session = fake
    srv.raise_posts[PROMPT] = [httpx.ConnectError("down")] * 3
    with pytest.raises(httpx.ConnectError):
        await session.inject("x", wake=True)
    assert session.idle and session._tasks == set()
    assert "inject.failed" in kinds(session)


async def test_on_background_called_with_job_and_errors_logged(tmp_path):
    seen = []
    _, _, session = make_session(tmp_path / "a", on_background=seen.append)
    await feed(session, job("running"))
    await settle(session)
    info = job("running")["data"]["info"]
    assert seen == [info] and session.background_jobs() == [info]
    await feed(session, job("completed"))
    assert session.background_jobs() == [] and kinds(session).count("background.ended") == 1

    def boom(j):
        raise RuntimeError("callback bug")

    _, _, other = make_session(tmp_path / "b", on_background=boom)
    await feed(other, job("running"))
    await settle(other)
    assert "background.callback_error" in kinds(other)


# ---- permissions, fork, compact --------------------------------------------

def asked(sid=SID, rid="per_1"):
    return ev("permission.asked", sid, id=rid, action="external_directory", resources=["/etc"])


def reply_path(sid=SID, rid="per_1"):
    return f"/api/session/{sid}/permission/{rid}/reply"


def permission_records(session):
    return [r for r in session.log.read() if r["kind"] == "permission"]


async def test_permission_default_rejects(fake):
    srv, _, session = fake
    await feed(session, asked())
    await settle(session)
    assert srv.posts(reply_path()) == [{"decision": "reject"}]
    [rec] = permission_records(session)
    assert rec["decision"] == "reject" and rec["status"] == 200


async def test_permission_callback_once_for_child_session(tmp_path):
    srv, _, session = make_session(tmp_path, on_permission=lambda req: "once")
    await feed(session, ev("session.created", "ses_child", parentID=SID), asked("ses_child"))
    await settle(session)
    assert srv.posts(reply_path("ses_child")) == [{"decision": "once"}]


@pytest.mark.parametrize("callback", [lambda req: "maybe", lambda req: 1 / 0])
async def test_permission_callback_error_rejects(tmp_path, callback):
    srv, _, session = make_session(tmp_path, on_permission=callback)
    await feed(session, asked())
    await settle(session)
    assert srv.posts(reply_path()) == [{"decision": "reject"}]
    assert permission_records(session)[0]["error"]


async def test_permission_reply_failure_is_logged(fake):
    srv, _, session = fake
    srv.fail_posts.add(reply_path())
    await feed(session, asked())
    await settle(session)
    [rec] = permission_records(session)
    assert rec["status"] == 500 and "error" in rec


async def test_fork_passes_before_and_logs_both(fake):
    srv, _, session = fake
    child = await session.fork("msg_x")
    assert srv.posts(f"/api/session/{SID}/fork") == [{"before": "msg_x"}]
    assert child.id == "ses_fork"
    for s in (session, child):
        [rec] = [r for r in s.log.read() if r["kind"] == "fork"]
        assert rec == {**rec, "parent": SID, "child": "ses_fork", "before": "msg_x"}
    await session.fork()
    assert srv.posts(f"/api/session/{SID}/fork")[-1] == {}


async def test_fork_and_compact_refuse_while_busy(fake):
    _, _, session = fake
    await feed(session, ev("session.execution.started"))
    with pytest.raises(SessionBusyError):
        await session.fork()
    with pytest.raises(SessionBusyError):
        await session.compact()


async def test_compact_returns_summary(fake):
    srv, _, session = fake
    task = asyncio.create_task(session.compact())
    await until(lambda: srv.posts(f"/api/session/{SID}/compact"))
    assert srv.posts(f"/api/session/{SID}/compact") == [{"delivery": "queue"}]
    await feed(session, ev("session.execution.started"), ev("session.compaction.started", reason="manual"),
               ev("session.compaction.ended", text="## Objective\n- x", tokens={"output": 3}),
               ev("session.execution.succeeded"))
    assert await asyncio.wait_for(task, 2) == "## Objective\n- x"
    [rec] = [r for r in session.log.read() if r["kind"] == "compact"]
    assert rec["text"] == "## Objective\n- x" and rec["tokens"] == {"output": 3}


async def test_compact_failure_raises(fake):
    srv, _, session = fake
    task = asyncio.create_task(session.compact())
    await until(lambda: srv.posts(f"/api/session/{SID}/compact"))
    await feed(session, ev("session.compaction.failed", error={"type": "x"}))
    with pytest.raises(RunError) as err:
        await asyncio.wait_for(task, 2)
    assert err.value.error == {"type": "x"}


# ---- records a trace needs -------------------------------------------------
async def test_prompt_writes_run_started_before_turn(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session, "hello")
    await feed(session, *run_events(mid))
    await asyncio.wait_for(task, 2)
    started = [r for r in session.log.read() if r["kind"] == "run.started"]
    assert len(started) == 1
    assert (started[0]["origin"], started[0]["id"], started[0]["text"]) == ("prompt", mid, "hello")
    assert kinds(session).index("run.started") < kinds(session).index("turn")


async def test_prompt_timeout_writes_turn_error(fake):
    _, _, session = fake
    with pytest.raises(TimeoutError):
        await session.prompt("hi", timeout=0.1)
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["error"]["type"] == "client.timeout"


async def test_non_run_error_under_prompt_writes_turn_error(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    srv.fail_gets = {f"/api/session/{SID}/message"}  # the history read inside _drive now gets a 500
    await feed(session, *run_events(mid))
    with pytest.raises(httpx.HTTPStatusError):
        await asyncio.wait_for(task, 2)
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["error"]["type"] == "client.error"


async def test_failed_send_writes_turn_error(fake):
    srv, _, session = fake
    srv.fail_posts.add(PROMPT)
    with pytest.raises(httpx.HTTPStatusError):
        await session.prompt("hi")
    assert kinds(session)[-2:] == ["run.started", "turn"]


async def test_inject_wake_on_idle_writes_run_started(fake):
    _, _, session = fake
    mid = await session.inject("fyi", wake=True)
    [r] = [r for r in session.log.read() if r["kind"] == "run.started"]
    assert (r["origin"], r["id"], r["text"]) == ("inject", mid, "fyi")
    session.close()


async def test_compact_failure_writes_compact_error(fake):
    srv, _, session = fake
    task = asyncio.create_task(session.compact(timeout=2))
    await until(lambda: srv.posts(f"/api/session/{SID}/compact"))
    await feed(session, ev("session.compaction.failed", error={"type": "provider.quota", "message": "limit"}))
    with pytest.raises(RunError):
        await task
    assert [r["origin"] for r in session.log.read() if r["kind"] == "run.started"] == ["compact"]
    [c] = [r for r in session.log.read() if r["kind"] == "compact"]
    assert c["error"]["type"] == "provider.quota"


async def test_close_writes_closed_once(fake):
    _, _, session = fake
    await session._fail(RuntimeError("server gone"))
    session.close()
    closed = [r for r in session.log.read() if r["kind"] == "closed"]
    assert len(closed) == 1 and closed[0]["reason"] == "server gone"


# ---- run ids and cancellation -----------------------------------------------
async def test_ending_records_carry_the_run_id(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    await feed(session, *run_events(mid))
    await asyncio.wait_for(task, 2)
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["run_id"] == mid
    ctask = asyncio.create_task(session.compact(timeout=2))
    await until(lambda: srv.posts(f"/api/session/{SID}/compact"))
    await feed(session, ev("session.compaction.ended", text="sum", tokens={}))
    await asyncio.wait_for(ctask, 2)
    [started] = [r for r in session.log.read() if r["kind"] == "run.started" and r["origin"] == "compact"]
    [compact] = [r for r in session.log.read() if r["kind"] == "compact"]
    assert started["id"] and compact["run_id"] == started["id"]


async def test_cancelled_prompt_writes_turn_cancelled(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["error"]["type"] == "client.cancelled" and turn["run_id"] == mid


async def test_cancelled_compact_writes_compact_cancelled(fake):
    srv, _, session = fake
    task = asyncio.create_task(session.compact(timeout=5))
    await until(lambda: srv.posts(f"/api/session/{SID}/compact"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    [c] = [r for r in session.log.read() if r["kind"] == "compact"]
    assert c["error"]["type"] == "client.cancelled"
