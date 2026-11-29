"""interrupt(), inject(interrupt=True), prompt(interrupt_on_timeout=True) against the fake server."""
import asyncio

import pytest

from opencode_client.session import RunError

from .fakes import ASSISTANT, SID, ev, feed, job, kinds, make_session, start_prompt, until

INTERRUPT = f"/api/session/{SID}/interrupt"
PROMPT = f"/api/session/{SID}/prompt"
ABORTED = {"type": "aborted", "message": "Step interrupted"}


def cancel_path(jid="job_1"):
    return f"/api/experimental/job/{jid}/cancel"


def background_result(inbox_id="msg_bg"):
    return ev("session.inbox.enqueued", inboxID=inbox_id,
              item={"type": "synthetic", "payload": {"text": '<background-result kind="subagent">'}})


def interrupted_events():
    return [ev("session.step.failed", error=ABORTED), ev("session.execution.interrupted")]


@pytest.fixture
def fake(tmp_path):
    return make_session(tmp_path)


async def running_prompt(srv, session):
    task, mid = await start_prompt(srv, session)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid))
    return task, mid


async def test_interrupt_stops_the_run_and_waits_until_idle(fake):
    srv, _, session = fake
    task, _ = await running_prompt(srv, session)
    stop = asyncio.create_task(session.interrupt())
    await until(lambda: srv.posts(INTERRUPT))
    assert srv.query(INTERRUPT) == [{}]  # no resume
    assert not stop.done()
    await feed(session, *interrupted_events())
    assert await asyncio.wait_for(stop, 2) is True and session.idle
    with pytest.raises(RunError) as err:
        await asyncio.wait_for(task, 2)
    assert err.value.error["type"] == "session.interrupted"
    assert "interrupt" in kinds(session)


async def test_session_is_usable_after_interrupt(fake):
    srv, _, session = fake
    task, _ = await running_prompt(srv, session)
    stop = asyncio.create_task(session.interrupt())
    await until(lambda: srv.posts(INTERRUPT))
    await feed(session, *interrupted_events())
    await asyncio.wait_for(stop, 2)
    with pytest.raises(RunError):
        await task
    task2, mid2 = await start_prompt(srv, session, "next")
    srv.messages = [ASSISTANT("msg_b", "ok", created=5)]
    await feed(session, ev("session.inbox.enqueued", inboxID=mid2), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid2), ev("session.execution.succeeded"))
    assert (await asyncio.wait_for(task2, 2)).text == "ok"


async def test_interrupt_when_nothing_runs_returns_false(fake):
    srv, _, session = fake
    assert await asyncio.wait_for(session.interrupt(), 2) is False
    assert srv.posts(INTERRUPT) == []


async def test_interrupt_cancels_background_jobs_and_the_run_their_results_start(fake):
    srv, _, session = fake
    task, _ = await running_prompt(srv, session)
    await feed(session, job("running"), ev("session.execution.succeeded"))  # parent idle, subagent works
    stop = asyncio.create_task(session.interrupt())
    await until(lambda: srv.posts(cancel_path()))
    assert srv.posts(INTERRUPT) == []  # the root was not running
    # the cancel's result wakes the parent: a new run starts, and interrupt() stops it too
    await feed(session, background_result(), job("cancelled"), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID="msg_bg"))
    await until(lambda: srv.posts(INTERRUPT))
    await feed(session, *interrupted_events())
    assert await asyncio.wait_for(stop, 2) is True and session.idle
    assert len(srv.posts(cancel_path())) == 1
    task.cancel()


async def test_interrupt_without_cancel_leaves_background_jobs(fake):
    srv, _, session = fake
    task, _ = await running_prompt(srv, session)
    await feed(session, job("running"))
    stop = asyncio.create_task(session.interrupt(cancel_background=False))
    await until(lambda: srv.posts(INTERRUPT))
    await feed(session, *interrupted_events())
    assert await asyncio.wait_for(stop, 2) is True
    assert srv.posts(cancel_path()) == [] and session.background_jobs() and not session.state.running
    task.cancel()


async def test_interrupt_times_out(fake):
    srv, _, session = fake
    task, _ = await running_prompt(srv, session)
    with pytest.raises(TimeoutError):
        await session.interrupt(timeout=0.2)  # the server never reports the run as stopped
    task.cancel()


async def test_waking_items_left_after_interrupt_do_not_keep_the_session_busy(fake):
    srv, _, session = fake
    session.interrupt_grace = 0.1
    task, _ = await running_prompt(srv, session)
    stop = asyncio.create_task(session.interrupt())
    await until(lambda: srv.posts(INTERRUPT))
    await feed(session, background_result("msg_left"), *interrupted_events())  # never delivered
    assert await asyncio.wait_for(stop, 2) is True and session.idle
    assert "msg_left" in session.state.quiet
    task.cancel()


async def test_inject_interrupt_redirects_the_running_run(fake):
    srv, _, session = fake
    task, mid = await running_prompt(srv, session)
    inject_id = await asyncio.wait_for(session.inject("stop that, say hi", interrupt=True), 2)
    body = srv.posts(PROMPT)[-1]
    assert body["id"] == inject_id and body["resume"] is True and body["delivery"] == "steer"
    assert srv.query(INTERRUPT) == [{"resume": "true"}]
    srv.messages = [ASSISTANT("msg_a", "hi", created=5)]
    await feed(session, ev("session.inbox.enqueued", inboxID=inject_id), *interrupted_events())
    assert not session.idle  # the redirect is waiting to be delivered
    await feed(session, ev("session.execution.started"), ev("session.inbox.delivered", inboxID=inject_id),
               ev("session.execution.succeeded"))
    turn = await asyncio.wait_for(task, 2)  # the run went on: no RunError
    assert turn.text == "hi"
    assert any(r["kind"] == "inject.queued" and r.get("interrupt") for r in session.log.read())


async def test_inject_interrupt_when_nothing_was_running_is_not_ignored_later(fake):
    srv, _, session = fake
    task, mid = await running_prompt(srv, session)
    srv.interrupt_result = False  # the run ended just before the interrupt arrived
    await asyncio.wait_for(session.inject("late", interrupt=True), 2)
    await feed(session, ev("session.execution.interrupted"))  # a later, real interrupt
    with pytest.raises(RunError):
        await asyncio.wait_for(task, 2)


async def test_inject_interrupt_when_idle_starts_a_run(fake):
    srv, _, session = fake
    mid = await session.inject("fyi", interrupt=True)
    assert srv.posts(INTERRUPT) == []
    assert srv.posts(PROMPT)[-1]["resume"] is True
    assert [r["origin"] for r in session.log.read() if r["kind"] == "run.started"] == ["inject"]
    session.close()


async def test_prompt_interrupt_on_timeout_leaves_session_usable(fake):
    srv, _, session = fake
    task = asyncio.create_task(session.prompt("long", timeout=0.3, interrupt_on_timeout=True))
    await until(lambda: srv.posts(PROMPT))
    mid = srv.posts(PROMPT)[-1]["id"]
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid))
    await until(lambda: srv.posts(INTERRUPT), timeout=2)
    await feed(session, *interrupted_events())
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(task, 2)
    assert session.idle
