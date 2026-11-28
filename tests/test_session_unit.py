"""Session behaviour against a fake opencode server (no model, no network)."""
import asyncio
import json

import httpx
import pytest

from opencode_client.events import EventBus
from opencode_client.queue import InjectQueue, format_marker
from opencode_client.server import OpencodeServer
from opencode_client.session import RunError, Session, SessionBusyError

SID = "ses_test"


class FakeServer:
    """Records requests; answers the endpoints Session uses."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict | None]] = []
        self.fail_posts: set[str] = set()
        self.status: dict = {}

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.01)  # behave like real I/O: yield to the event loop
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        path = request.url.path
        if request.method == "POST" and path in self.fail_posts:
            return httpx.Response(500, json={"error": "boom"})
        if path == "/session/status":
            return httpx.Response(200, json=self.status)
        if path == f"/session/{SID}/message" and request.method == "GET":
            return httpx.Response(200, json=[])
        if path == f"/session/{SID}/fork":
            return httpx.Response(200, json={"id": "ses_child"})
        return httpx.Response(200, json={})

    def posts(self, path: str) -> list[dict | None]:
        return [b for m, p, b in self.requests if m == "POST" and p == path]


async def settle(session) -> None:
    """Let background work (permission replies) finish."""
    await asyncio.sleep(0.05)
    if session._tasks:
        await asyncio.gather(*session._tasks)


@pytest.fixture
def fake(tmp_path):
    fake = FakeServer()
    http = httpx.AsyncClient(base_url="http://fake", transport=httpx.MockTransport(fake))
    server = OpencodeServer(http, EventBus(http), InjectQueue(tmp_path / "inject"), log_dir=tmp_path / "logs")
    return fake, Session(server, SID)


def status(kind: str, **extra) -> dict:
    return {"type": "session.status", "properties": {"sessionID": SID, "status": {"type": kind, **extra}}}


IDLE = {"type": "session.idle", "properties": {"sessionID": SID}}


async def test_idle_inject_sends_noreply_message(fake):
    server, session = fake
    item = await session.inject("price changed to 42")

    [body] = server.posts(f"/session/{SID}/message")
    assert body["noReply"] is True
    assert body["parts"] == [{"type": "text", "text": format_marker(item).lstrip("\n")}]
    delivered = [r for r in session.log.read() if r["kind"] == "inject.delivered"]
    assert [(r["id"], r["via"]) for r in delivered] == [(item.id, "message")]


async def test_wake_inject_sends_prompt_async(fake):
    server, session = fake
    item = await session.inject("urgent: stop", wake=True)

    [body] = server.posts(f"/session/{SID}/prompt_async")
    assert "noReply" not in body
    assert item.id in body["parts"][0]["text"]
    assert server.posts(f"/session/{SID}/message") == []


async def test_busy_inject_is_queued_not_sent(fake):
    server, session = fake
    await session._on_event(status("busy"))
    await session.inject("later")

    assert server.posts(f"/session/{SID}/message") == []
    assert session.server.queue.pending(SID) == 1


async def test_error_then_idle_drains_queue(fake):
    server, session = fake
    await session._on_event(status("busy"))
    await session.inject("queued while busy")
    await session._on_event({"type": "session.error",
                             "properties": {"sessionID": SID, "error": {"name": "APIError"}}})
    await session._on_event(IDLE)

    assert len(server.posts(f"/session/{SID}/message")) == 1
    assert session.busy is False
    assert session.server.queue.pending(SID) == 0


async def test_tool_result_marker_logged_once(fake):
    server, session = fake
    await session._on_event(status("busy"))
    item = await session.inject("new info")
    session.server.queue.claim_all(SID)  # what the plugin does
    part_event = {"type": "message.part.updated", "properties": {"sessionID": SID, "part": {
        "type": "tool", "tool": "bash", "callID": "call_1",
        "state": {"status": "completed", "output": "hi" + format_marker(item)}}}}

    await session._on_event(part_event)
    await session._on_event(part_event)

    delivered = [r for r in session.log.read() if r["kind"] == "inject.delivered"]
    assert [(r["id"], r["via"], r["callID"], r["tool"]) for r in delivered] == [(item.id, "tool_result", "call_1", "bash")]


async def test_prompt_raises_run_error_after_session_error(fake):
    server, session = fake
    task = asyncio.create_task(session.prompt("hi"))
    await asyncio.sleep(0.05)
    await session._on_event({"type": "session.error",
                             "properties": {"sessionID": SID, "error": {"name": "APIError", "data": {"message": "boom"}}}})
    await session._on_event(IDLE)

    with pytest.raises(RunError, match="boom"):
        await asyncio.wait_for(task, 2)


async def test_retry_requiring_user_action_aborts_and_raises(fake):
    server, session = fake
    task = asyncio.create_task(session.prompt("hi"))
    await asyncio.sleep(0.05)
    await session._on_event(status("retry", attempt=1, message="Free usage exceeded",
                                   action={"reason": "free_tier_limit", "provider": "opencode",
                                           "title": "Free limit reached", "message": "Subscribe", "label": "Go"}))

    await session._on_event({"type": "session.error", "properties": {  # opencode reports the abort
        "sessionID": SID, "error": {"name": "MessageAbortedError", "data": {"message": "aborted"}}}})

    with pytest.raises(RunError, match="Free usage exceeded"):
        await asyncio.wait_for(task, 2)
    assert len(server.posts(f"/session/{SID}/abort")) == 1
    assert session.busy is False


def permission_event(pid: str = "per_1") -> dict:
    return {"type": "permission.asked", "properties": {
        "id": pid, "sessionID": SID, "permission": "bash", "patterns": ["rm -rf /tmp/x"], "metadata": {}, "always": []}}


async def test_permission_default_rejects(fake):
    server, session = fake
    await session._on_event(permission_event())
    await settle(session)

    assert server.posts(f"/session/{SID}/permissions/per_1") == [{"response": "reject"}]
    [rec] = [r for r in session.log.read() if r["kind"] == "permission"]
    assert rec["decision"] == "reject" and rec["request"]["permission"] == "bash"


async def test_permission_callback_decision_sent(fake):
    server, session = fake
    seen = []

    async def allow(request):
        seen.append(request["patterns"])
        return "once"

    session.on_permission = allow
    await session._on_event(permission_event("per_2"))
    await settle(session)

    assert seen == [["rm -rf /tmp/x"]]
    assert server.posts(f"/session/{SID}/permissions/per_2") == [{"response": "once"}]


async def test_permission_callback_error_rejects(fake):
    server, session = fake

    def broken(request):
        raise RuntimeError("callback bug")

    session.on_permission = broken
    await session._on_event(permission_event("per_3"))
    await settle(session)

    assert server.posts(f"/session/{SID}/permissions/per_3") == [{"response": "reject"}]
    [rec] = [r for r in session.log.read() if r["kind"] == "permission"]
    assert rec["decision"] == "reject" and "callback bug" in rec["error"]


async def test_fork_and_compact_refuse_while_busy(fake):
    server, session = fake
    await session._on_event(status("busy"))
    with pytest.raises(SessionBusyError):
        await session.fork()
    with pytest.raises(SessionBusyError):
        await session.compact()
    assert server.posts(f"/session/{SID}/fork") == [] and server.posts(f"/session/{SID}/summarize") == []


async def test_fork_logs_in_both_sessions(fake):
    server, session = fake
    child = await session.fork(at_message_id="msg_5")

    assert child.id == "ses_child"
    assert server.posts(f"/session/{SID}/fork") == [{"messageID": "msg_5"}]
    for s in (session, child):
        [rec] = [r for r in s.log.read() if r["kind"] == "fork"]
        assert (rec["parent"], rec["child"], rec["at_message_id"]) == (SID, "ses_child", "msg_5")


async def test_compact_sends_model_and_waits_for_compacted(fake):
    server, session = fake
    task = asyncio.create_task(session.compact())
    await asyncio.sleep(0.05)
    assert not task.done()
    await session._on_event({"type": "session.compacted", "properties": {"sessionID": SID}})
    await asyncio.wait_for(task, 2)

    assert server.posts(f"/session/{SID}/summarize") == [{"providerID": "opencode", "modelID": "big-pickle"}]
    assert [r["kind"] for r in session.log.read() if r["kind"] == "compact"] == ["compact"]


# ---- review fixes -------------------------------------------------------

async def test_failed_send_keeps_item_queued(fake):
    server, session = fake
    server.fail_posts.add(f"/session/{SID}/message")
    with pytest.raises(httpx.HTTPStatusError):
        await session.inject("must not be lost")

    assert session.server.queue.pending(SID) == 1
    assert not [r for r in session.log.read() if r["kind"] == "inject.delivered"]
    server.fail_posts.clear()
    await session._on_event(status("idle"))
    assert session.server.queue.pending(SID) == 0
    assert len([r for r in session.log.read() if r["kind"] == "inject.delivered"]) == 1


async def test_wait_idle_returns_only_after_drain_delivered(fake):
    server, session = fake
    await session._on_event(status("busy"))
    await session.inject("leftover")
    seen = []

    async def waiter():
        await session.wait_idle()
        seen.append(len(server.posts(f"/session/{SID}/message")))

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0.02)
    await session._on_event(status("idle"))
    await asyncio.wait_for(task, 2)
    assert seen == [1]


async def test_wake_drain_keeps_session_busy_across_double_idle(fake):
    server, session = fake
    await session._on_event(status("busy"))
    await session.inject("urgent", wake=True)
    await session._on_event(status("idle"))   # opencode sends both events at run end
    await session._on_event(IDLE)

    assert len(server.posts(f"/session/{SID}/prompt_async")) == 1
    assert session.busy is True               # the wake run we started is pending
    with pytest.raises(SessionBusyError):
        await session.fork()
    await session._on_event(status("busy"))
    await session._on_event(status("idle"))
    assert session.busy is False


async def test_early_prompt_failure_raises_instead_of_hanging(fake):
    server, session = fake
    task = asyncio.create_task(session.prompt("hi"))
    await asyncio.sleep(0.05)
    # run failed before it started: only session.error, no busy/idle events; server says idle
    await session._on_event({"type": "session.error", "properties": {
        "sessionID": SID, "error": {"name": "UnknownError", "data": {"message": "agent not found"}}}})

    with pytest.raises(RunError, match="agent not found"):
        await asyncio.wait_for(task, 2)
    assert session.busy is False


async def test_stale_idle_does_not_end_prompt_early(fake):
    server, session = fake
    task = asyncio.create_task(session.prompt("hi"))
    await asyncio.sleep(0.05)
    await session._on_event(IDLE)              # left over from a previous run
    await asyncio.sleep(0.05)
    assert not task.done()
    await session._on_event(status("busy"))
    await session._on_event(status("idle"))
    await asyncio.wait_for(task, 2)


async def test_subagent_permission_answered_and_logged(fake):
    server, session = fake
    session.on_permission = lambda req: "once"
    await session.server.bus._dispatch(json.dumps({"type": "session.created", "properties": {
        "sessionID": "ses_sub", "info": {"id": "ses_sub", "parentID": SID}}}))
    await session.server.bus._dispatch(json.dumps({"type": "permission.asked", "properties": {
        "id": "per_9", "sessionID": "ses_sub", "permission": "read", "patterns": [".env"],
        "metadata": {}, "always": []}}))
    await settle(session)

    assert server.posts("/session/ses_sub/permissions/per_9") == [{"response": "once"}]
    logged = [r for r in session.log.read() if r["kind"] == "event"]
    assert any(r["event"]["properties"].get("sessionID") == "ses_sub" for r in logged)


async def test_compact_raises_run_error_on_failure(fake):
    server, session = fake
    task = asyncio.create_task(session.compact(timeout=5))
    await asyncio.sleep(0.05)
    await session._on_event({"type": "session.error", "properties": {
        "sessionID": SID, "error": {"name": "APIError", "data": {"message": "provider down"}}}})

    with pytest.raises(RunError, match="provider down"):
        await asyncio.wait_for(task, 2)


async def test_slow_permission_callback_does_not_block_events(fake):
    server, session = fake
    gate = asyncio.Event()

    async def ask_human(request):
        await gate.wait()
        return "always"

    session.on_permission = ask_human
    await asyncio.wait_for(session._on_event(permission_event("per_7")), 1)
    await asyncio.wait_for(session._on_event(status("busy")), 1)
    assert session.busy is True
    gate.set()
    await settle(session)
    assert server.posts(f"/session/{SID}/permissions/per_7") == [{"response": "always"}]
